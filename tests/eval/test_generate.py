"""Gold set generation with a fake drafter: seeds, automatic checks and the loop."""

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from ragulation.eval.generate import (
    Draft,
    GenerationError,
    Rejection,
    Seed,
    Verification,
    generate_gold,
    is_near_duplicate,
    structural_problem,
)
from ragulation.eval.progress import Progress
from ragulation.ingest.corpus import Corpus
from ragulation.ingest.models import CrossReference, Manifest, Source, Unit
from ragulation.llm import UsageCallback, track_usage

LONG = " and this sentence makes the provision long enough to be a good seed for a question"


def _unit(unit_id: str, kind: str, text: str = "", children: list[str] | None = None) -> Unit:
    parent = ".".join(unit_id.split(".")[:-1]) if kind in ("paragraph", "point") else None
    return Unit(
        id=unit_id,
        regulation="AIA" if unit_id.startswith("AIA") else "GDPR",
        kind=kind,
        label=unit_id.split(".")[-1],
        text=text,
        parent_id=parent,
        children=children or [],
    )


@pytest.fixture
def corpus() -> Corpus:
    units = [
        _unit("AIA.Art5", "article", children=["AIA.Art5.1"]),
        _unit("AIA.Art5.1", "paragraph", "Emotion recognition at work is prohibited" + LONG),
        _unit("AIA.Art6", "article", children=["AIA.Art6.1", "AIA.Art6.2"]),
        _unit(
            "AIA.Art6.1",
            "paragraph",
            "Without prejudice to Article 5, systems are high-risk" + LONG,
        ),
        _unit(
            "AIA.Art6.2",
            "paragraph",
            "Biometric data is processed under Regulation 2016/679" + LONG,
        ),
        _unit("GDPR.Art9", "article", children=["GDPR.Art9.1"]),
        _unit(
            "GDPR.Art9.1", "paragraph", "Processing of biometric data shall be prohibited" + LONG
        ),
    ]
    edges = [
        CrossReference(
            source_id="AIA.Art6.1", target_id="AIA.Art5", matched_text="Article 5", resolved=True
        ),
        CrossReference(
            source_id="AIA.Art6.2", target_id="GDPR.Art9.1", matched_text="Art 9", resolved=True
        ),
    ]
    manifest = Manifest(
        sources=[
            Source(regulation="AIA", celex="32024R1689", url="u", fetched_at="t", sha256="aaa"),
            Source(regulation="GDPR", celex="32016R0679", url="u", fetched_at="t", sha256="ggg"),
        ]
    )
    return Corpus(manifest, units, {unit.id: unit for unit in units}, edges)


class FakeDrafter:
    """Cites exactly the seed Units, and every question is different."""

    def __init__(self) -> None:
        self.count = 0

    def draft(self, seed: Seed, context: str) -> Draft:
        self.count += 1
        # A made-up word per draft ("kbzz", "kczz", ...) keeps every question
        # different enough to pass the near-duplicate check.
        word = ("k" + "".join(chr(ord("a") + int(d)) for d in str(self.count))).ljust(4, "z")
        return Draft(
            question=f"What does {word} mean for {seed.topic or ' '.join(seed.unit_ids)}?",
            reference_answer="An answer.",
            expected_units=list(seed.unit_ids),
        )

    def verify(self, seed: Seed, draft: Draft, context: str) -> Verification:
        return Verification(ok=True, reason="fine")


SMALL = {"lookup": 2, "multi-hop": 1, "cross-regulation": 1, "unanswerable": 2}


def test_generates_the_target_mix_with_fingerprints(corpus: Corpus) -> None:
    gold = generate_gold(corpus, FakeDrafter(), model="fake", targets=SMALL)
    categories = [q.category for q in gold.questions]
    assert categories.count("lookup") == 2
    assert categories.count("multi-hop") == 1
    assert categories.count("cross-regulation") == 1
    assert categories.count("unanswerable") == 2
    assert gold.corpus_hashes == {"AIA": "aaa", "GDPR": "ggg"}

    cross = next(q for q in gold.questions if q.category == "cross-regulation")
    assert cross.id == "cross-regulation-001"
    assert cross.expected_ids == ["AIA.Art6.2", "GDPR.Art9.1"]
    assert all(len(unit.fingerprint) == 64 for unit in cross.expected_units + cross.seed_units)
    assert cross.origin == "llm" and cross.reviewed is False and cross.version == 1


def test_same_seed_picks_the_same_seed_units(corpus: Corpus) -> None:
    first = generate_gold(corpus, FakeDrafter(), model="fake", seed=7, targets=SMALL)
    second = generate_gold(corpus, FakeDrafter(), model="fake", seed=7, targets=SMALL)
    assert [q.seed_units for q in first.questions] == [q.seed_units for q in second.questions]


class RejectsFirstDraft(FakeDrafter):
    def __init__(self) -> None:
        super().__init__()
        self.verified = 0

    def verify(self, seed: Seed, draft: Draft, context: str) -> Verification:
        self.verified += 1
        return Verification(ok=self.verified > 1, reason="only the first one fails")


def test_reports_progress_and_rejected_drafts(corpus: Corpus) -> None:
    seen: list[Progress] = []
    generate_gold(
        corpus,
        RejectsFirstDraft(),
        model="fake",
        targets={"unanswerable": 2},
        max_workers=1,
        on_progress=seen.append,
    )
    assert seen == [
        Progress("unanswerable", done=0, total=2),
        Progress("unanswerable", done=0, total=2, rejected=1),
        Progress("unanswerable", done=1, total=2, rejected=1),
        Progress("unanswerable", done=2, total=2, rejected=1),
    ]


def test_reports_why_a_draft_was_rejected(corpus: Corpus) -> None:
    rejections: list[Rejection] = []
    generate_gold(
        corpus,
        RejectsFirstDraft(),
        model="fake",
        targets={"unanswerable": 1},
        max_workers=1,
        on_reject=rejections.append,
    )
    assert len(rejections) == 1
    assert rejections[0].category == "unanswerable"
    assert rejections[0].question.startswith("What does")
    assert "only the first one fails" in rejections[0].reason


class SameQuestionTwice(FakeDrafter):
    def draft(self, seed: Seed, context: str) -> Draft:
        draft = super().draft(seed, context)
        if self.count <= 2:
            return draft.model_copy(update={"question": "Is this the same question?"})
        return draft


def test_reports_near_duplicates_as_the_reason(corpus: Corpus) -> None:
    rejections: list[Rejection] = []
    generate_gold(
        corpus,
        SameQuestionTwice(),
        model="fake",
        targets={"unanswerable": 2},
        max_workers=1,
        on_reject=rejections.append,
    )
    assert [r.reason for r in rejections] == ["too similar to an accepted question"]


class RejectingVerifier(FakeDrafter):
    def verify(self, seed: Seed, draft: Draft, context: str) -> Verification:
        return Verification(ok=False, reason="the text doesn't answer it")


def test_fails_clearly_when_too_few_drafts_pass(corpus: Corpus) -> None:
    with pytest.raises(GenerationError, match="lookup: only 0 of 2"):
        generate_gold(corpus, RejectingVerifier(), model="fake", targets=SMALL)


@pytest.mark.parametrize(
    ("seed_ids", "expected", "problem"),
    [
        (("AIA.Art5",), ["AIA.Art5.1"], None),  # inside the seed: fine
        (("AIA.Art5",), ["AIA.Art99"], "not in the Corpus"),
        (("AIA.Art5",), ["AIA.Art6.1"], "outside the seed"),
        (("AIA.Art6.1", "AIA.Art5"), ["AIA.Art6.1"], "AIA.Art5 is not covered"),
        (("AIA.Art5",), [], "no Expected Units"),
    ],
)
def test_structural_checks(
    corpus: Corpus, seed_ids: tuple[str, ...], expected: list[str], problem: str | None
) -> None:
    draft = Draft(question="q", reference_answer="a", expected_units=expected)
    result = structural_problem(draft, Seed("multi-hop", seed_ids), corpus.units)
    if problem is None:
        assert result is None
    else:
        assert result is not None and problem in result


def test_unanswerable_drafts_must_not_cite_anything(corpus: Corpus) -> None:
    draft = Draft(question="q", reference_answer="a", expected_units=["AIA.Art5"])
    assert structural_problem(draft, Seed("unanswerable", topic="t"), corpus.units) is not None


def test_near_duplicates() -> None:
    accepted = ["Is emotion recognition in the workplace prohibited under the AI Act?"]
    assert is_near_duplicate(
        "Is emotion recognition in the workplace prohibited under the AI Act", accepted
    )
    assert not is_near_duplicate("Which biometric data does the GDPR treat as special?", accepted)


class CountingDrafter(FakeDrafter):
    """Calls a fake chat model on every draft, so drafting has token usage."""

    def __init__(self) -> None:
        super().__init__()
        reply = AIMessage(
            content="ok",
            usage_metadata={"input_tokens": 100, "output_tokens": 10, "total_tokens": 110},
            response_metadata={"model_name": "claude-opus-5-5"},
        )
        self.model = GenericFakeChatModel(messages=iter([reply] * 100), callbacks=[UsageCallback()])

    def draft(self, seed: Seed, context: str) -> Draft:
        self.model.invoke("draft")
        return super().draft(seed, context)


def test_usage_in_drafting_threads_reaches_the_callers_tracker(corpus: Corpus) -> None:
    with track_usage() as tracker:
        gold = generate_gold(corpus, CountingDrafter(), model="fake", targets=SMALL)
    # One draft per accepted question here, since every draft passes.
    assert tracker.input_tokens == 100 * len(gold.questions)
