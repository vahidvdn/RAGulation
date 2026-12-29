"""Generate the Gold set with an LLM (ADR 0003).

For each Question category we:

1. pick **seed Units** from the Corpus with a fixed random seed (so the picks
   are repeatable), e.g. a Definition for Lookup, or a Cross-reference
   AIA -> GDPR for Cross-regulation;
2. ask the drafting model (`chat_model`) to write a question, a reference
   answer and the Expected Units, using only the seed text;
3. run the automatic checks and throw away any draft that fails:
   - every Expected Unit exists in the Corpus,
   - the Expected Units cover the seeds (are them or lie inside them),
   - the question is not a near-copy of one already accepted,
   - a second model call confirms the seed text answers it (for
     Unanswerable questions: that the closest Units by keyword *don't*);
4. repeat until every category reaches its target.

Drafting and checking run up to 10 candidates at once: nothing is timed here.
"""

import random
import re
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import islice
from typing import Any, Protocol

from pydantic import BaseModel, Field

from ragulation.eval.gold import (
    Category,
    FingerprintedUnit,
    GoldQuestion,
    GoldSet,
    corpus_hashes,
    fingerprint,
)
from ragulation.eval.progress import OnProgress, Progress, ignore_progress
from ragulation.eval.scoring import is_within, to_article_level
from ragulation.ingest.corpus import Corpus, full_text
from ragulation.ingest.models import Unit, is_unit_id
from ragulation.llm import get_chat_model

TARGETS: dict[Category, int] = {
    "lookup": 15,
    "multi-hop": 15,
    "cross-regulation": 10,
    "unanswerable": 10,
}

# Seeds whose full text is longer than this are skipped. Huge Articles (like
# AIA Art. 3 with 68 definitions) make vague questions and cost more.
MAX_SEED_CHARS = 15_000

# Questions sharing more than this share of their words count as near-copies.
DUPLICATE_THRESHOLD = 0.8

# Topics the Corpus does not answer, by design. Each Unanswerable question is
# drafted from one of these.
UNANSWERABLE_TOPICS = [
    "the exact fine in euros a German court imposed in a specific AI Act case",
    "rules of the EU Data Act on access to connected-device data",
    "how the Digital Services Act regulates online marketplaces",
    "the US federal approach to regulating AI",
    "which national authority in Spain supervises AI systems, by name",
    "court rulings interpreting the AI Act after it was published",
    "the content of guidelines the Commission adopted after the AI Act entered into force",
    "rules of the ePrivacy Directive on cookies",
    "the salary of members of the European Data Protection Board",
    "what the NIS2 Directive requires for incident reporting",
    "the UK's post-Brexit data protection law",
    "tax treatment of AI-generated income",
    "the number of high-risk AI systems registered in the EU database to date",
    "which companies have been fined under the GDPR and how much",
    "copyright ownership of works generated entirely by AI",
    "the Cyber Resilience Act's requirements for software updates",
    "employment law on how many hours a human overseer may work",
    "rules of the Medical Device Regulation on clinical trials",
    "the AI policy of China",
    "the official EU budget allocated to the AI Office for 2027",
    "the DORA Regulation's rules for financial ICT providers",
    "liability rules of the proposed AI Liability Directive",
    "how long national courts take to decide GDPR damage claims",
    "the precise date a specific company must comply, given its own product launch plans",
]


@dataclass(frozen=True)
class Seed:
    """What a Gold question is grown from: seed Units, or a topic for Unanswerable."""

    category: Category
    unit_ids: tuple[str, ...] = ()
    topic: str | None = None


class Draft(BaseModel):
    question: str = Field(description="The question, as a user would ask it.")
    reference_answer: str = Field(description="A short, correct answer based only on the text.")
    expected_units: list[str] = Field(
        description="Unit IDs (from the [brackets]) that a correct answer must cite. "
        "Empty for an unanswerable question."
    )


class Verification(BaseModel):
    ok: bool = Field(description="True if the check passes.")
    reason: str = Field(description="One sentence explaining why.")


class Drafter(Protocol):
    """Writes and verifies drafts. The real one calls an LLM; tests use a fake."""

    def draft(self, seed: Seed, context: str) -> Draft: ...

    def verify(self, seed: Seed, draft: Draft, context: str) -> Verification: ...


class GenerationError(RuntimeError):
    pass


# --- Seeds ------------------------------------------------------------------


def seed_candidates(category: Category, corpus: Corpus, rng: random.Random) -> list[Seed]:
    """Every possible seed for a category, shuffled with `rng`."""
    units = corpus.units

    def small(*unit_ids: str) -> bool:
        return all(len(full_text(unit_id, units)) <= MAX_SEED_CHARS for unit_id in unit_ids)

    seeds: list[Seed]
    if category == "lookup":
        seeds = [
            Seed(category, (unit.id,))
            for unit in corpus.unit_list
            if unit.kind in ("definition", "paragraph") and len(unit.text) >= 80 and small(unit.id)
        ]
    elif category == "unanswerable":
        seeds = [Seed(category, topic=topic) for topic in UNANSWERABLE_TOPICS]
    else:
        pairs = {(edge.source_id, edge.target_id) for edge in corpus.edges if edge.resolved}
        seeds = [
            Seed(category, (source, target))
            # `sorted` makes the order fixed before shuffling; sets have no order.
            for source, target in sorted(pairs)
            if target in units
            and units[target].kind != "regulation"
            and _fits(category, source, target)
            and small(source, target)
        ]
    rng.shuffle(seeds)
    return seeds


def _fits(category: Category, source: str, target: str) -> bool:
    source_reg, target_reg = source.split(".")[0], target.split(".")[0]
    if category == "cross-regulation":
        return source_reg == "AIA" and target_reg == "GDPR"
    # Multi-hop: two different Articles of the same Regulation, starting from binding text.
    return (
        source_reg == target_reg
        and ".Rec" not in source
        and to_article_level(source) != to_article_level(target)
    )


# --- Context shown to the model -------------------------------------------------


def render_units(unit_ids: tuple[str, ...] | list[str], units: dict[str, Unit]) -> str:
    """Seed text with each sub-Unit's ID in [brackets], so the model can cite precisely."""
    blocks = []
    for unit_id in unit_ids:
        lines: list[str] = []
        _render(unit_id, units, lines)
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _render(unit_id: str, units: dict[str, Unit], lines: list[str]) -> None:
    unit = units[unit_id]
    words = " ".join(part for part in (unit.heading, unit.text) if part)
    lines.append(f"[{unit.id}] {words}".rstrip())
    for child_id in unit.children:
        _render(child_id, units, lines)


_STOPWORDS = {"what", "which", "when", "does", "that", "this", "with", "from", "under", "have"}


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]{4,}", text.lower()) if w not in _STOPWORDS}


def keyword_search(question: str, corpus: Corpus, top: int = 5) -> list[str]:
    """The Units sharing the most words with the question. Crude, but no LLM needed."""
    wanted = _words(question)
    scored = [
        (len(wanted & _words(f"{unit.heading or ''} {unit.text}")), unit.id)
        for unit in corpus.unit_list
        if unit.text
    ]
    scored.sort(key=lambda pair: (-pair[0], pair[1]))  # most shared words first
    return [unit_id for score, unit_id in scored[:top] if score > 0]


# --- Checks -----------------------------------------------------------------------


def structural_problem(draft: Draft, seed: Seed, units: dict[str, Unit]) -> str | None:
    """Checks 1 and 2. Returns why the draft is rejected, or None if it passes."""
    if seed.category == "unanswerable":
        return (
            "an unanswerable question must have no Expected Units" if draft.expected_units else None
        )
    if not draft.expected_units:
        return "no Expected Units"
    for unit_id in draft.expected_units:
        if not is_unit_id(unit_id) or unit_id not in units:
            return f"Expected Unit {unit_id} is not in the Corpus"
        if not any(is_within(unit_id, seed_id) for seed_id in seed.unit_ids):
            return f"Expected Unit {unit_id} is outside the seed Units"
    for seed_id in seed.unit_ids:
        if not any(is_within(unit_id, seed_id) for unit_id in draft.expected_units):
            return f"seed Unit {seed_id} is not covered by the Expected Units"
    return None


def is_near_duplicate(question: str, accepted: list[str]) -> bool:
    """Check 3: more than 80% word overlap (Jaccard) with an accepted question."""
    words = _words(question)
    for other in accepted:
        other_words = _words(other)
        union = words | other_words
        if union and len(words & other_words) / len(union) > DUPLICATE_THRESHOLD:
            return True
    return False


# --- The loop ---------------------------------------------------------------------


@dataclass(frozen=True)
class Rejection:
    """A draft that failed one of the four checks, and why."""

    category: Category
    question: str
    reason: str


# `(rejection: Rejection) => void` in TypeScript.
OnReject = Callable[[Rejection], None]


def ignore_rejection(rejection: Rejection) -> None:
    """The default callback: do nothing."""


def generate_gold(
    corpus: Corpus,
    drafter: Drafter,
    *,
    model: str,
    seed: int = 42,
    targets: dict[Category, int] = TARGETS,
    max_workers: int = 10,
    max_attempts_per_question: int = 4,
    on_progress: OnProgress = ignore_progress,
    on_reject: OnReject = ignore_rejection,
) -> GoldSet:
    rng = random.Random(seed)
    questions: list[GoldQuestion] = []
    accepted_so_far: list[str] = []  # every accepted question, for the near-duplicate check

    # One pool for the whole generation, like `p-limit(10)` shared by every category.
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for category, target in targets.items():
            candidates = iter(seed_candidates(category, corpus, rng))
            accepted = _fill_category(
                category,
                target,
                candidates,
                corpus,
                drafter,
                pool,
                accepted_so_far,
                max_attempts=target * max_attempts_per_question,
                on_progress=on_progress,
                on_reject=on_reject,
            )
            questions += [
                _to_gold_question(f"{category}-{n:03d}", question_seed, draft, corpus.units)
                # `enumerate(..., start=1)` gives (1, item), (2, item), ...
                for n, (question_seed, draft) in enumerate(accepted, start=1)
            ]

    return GoldSet(
        corpus_hashes=corpus_hashes(corpus),
        model=model,
        seed=seed,
        generated_at=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        questions=questions,
    )


def _fill_category(
    category: Category,
    target: int,
    candidates: Iterator[Seed],
    corpus: Corpus,
    drafter: Drafter,
    pool: ThreadPoolExecutor,
    accepted_so_far: list[str],
    max_attempts: int,
    on_progress: OnProgress,
    on_reject: OnReject,
) -> list[tuple[Seed, Draft]]:
    accepted: list[tuple[Seed, Draft]] = []
    attempts = 0
    rejected = 0
    on_progress(Progress(category, 0, target))
    while len(accepted) < target:
        # Try as many seeds as we still need, all at once. `islice(it, n)` takes
        # the next n items from an iterator, like a lazy `.slice(0, n)`.
        batch = list(islice(candidates, target - len(accepted)))
        if not batch or attempts >= max_attempts:
            raise GenerationError(
                f"{category}: only {len(accepted)} of {target} questions passed the checks "
                f"after {attempts} attempts."
            )
        attempts += len(batch)
        # Each task runs in a copy of *this* thread's context, so the worker
        # threads report token usage to the caller's `track_usage()` tracker.
        # (A ContextVar set here is not visible in pool threads otherwise.)
        futures = [
            pool.submit(copy_context().run, _draft_and_check, s, corpus, drafter) for s in batch
        ]
        for seed, future in zip(batch, futures, strict=True):
            draft, problem = future.result()  # waits for that task, like `await promise`
            if problem is None and is_near_duplicate(draft.question, accepted_so_far):
                problem = "too similar to an accepted question"
            if problem is not None:
                rejected += 1
                on_reject(Rejection(category, draft.question, problem))
            else:
                accepted.append((seed, draft))
                accepted_so_far.append(draft.question)
            on_progress(Progress(category, len(accepted), target, rejected))
    return accepted


def _draft_and_check(seed: Seed, corpus: Corpus, drafter: Drafter) -> tuple[Draft, str | None]:
    """Draft one question and run checks 1, 2 and 4.

    Returns the draft and what's wrong with it (None if it passed).
    """
    if seed.category == "unanswerable":
        context = f"TOPIC: {seed.topic}"
    else:
        context = render_units(seed.unit_ids, corpus.units)
    draft = drafter.draft(seed, context)
    problem = structural_problem(draft, seed, corpus.units)
    if problem is not None:
        return draft, problem
    if seed.category == "unanswerable":
        # Check against the Units most likely to answer it.
        context = render_units(keyword_search(draft.question, corpus), corpus.units)
    verdict = drafter.verify(seed, draft, context)
    return draft, None if verdict.ok else f"the second model check said: {verdict.reason}"


def _to_gold_question(qid: str, seed: Seed, draft: Draft, units: dict[str, Unit]) -> GoldQuestion:
    def fingerprinted(unit_ids: list[str] | tuple[str, ...]) -> list[FingerprintedUnit]:
        return [FingerprintedUnit(unit_id=u, fingerprint=fingerprint(u, units)) for u in unit_ids]

    return GoldQuestion(
        id=qid,
        category=seed.category,
        question=draft.question,
        reference_answer=draft.reference_answer,
        expected_units=fingerprinted(draft.expected_units),
        seed_units=fingerprinted(seed.unit_ids),
    )


# --- The real drafter -------------------------------------------------------------

_INSTRUCTIONS: dict[Category, str] = {
    "lookup": "Write a question that this one passage of the law answers directly.",
    "multi-hop": (
        "In the two passages below, the first refers to the second. Write a "
        "question that can only be answered by combining both of them."
    ),
    "cross-regulation": (
        "The first passage is from the EU AI Act and refers to the second, from the "
        "GDPR. Write a question that can only be answered by combining both regulations."
    ),
    "unanswerable": (
        "Write a realistic question about the topic below that a user of an EU AI Act and "
        "GDPR assistant might ask, but that the text of those two regulations does NOT "
        "answer. The reference answer should say the regulations don't cover it. "
        "Leave expected_units empty."
    ),
}

_DRAFT_PROMPT = """\
You are writing benchmark questions for a question-answering assistant over the
EU AI Act (AIA) and the GDPR.

{instruction}

Rules:
- Ask the way a compliance officer or developer would, in plain English. Don't
  mention Unit IDs or article numbers in the question.
- The reference answer must rely only on the text below, in 1-3 sentences.
- expected_units: the most precise Unit IDs (from the [brackets]) whose text a
  correct answer must cite. Include at least one Unit from each passage.

{context}
"""

_VERIFY_PROMPT = """\
You check one benchmark question for an EU AI Act and GDPR assistant.

QUESTION: {question}
REFERENCE ANSWER: {reference_answer}

TEXT:
{context}

{check}
"""

_CHECK_ANSWERABLE = (
    "Set ok=true only if the TEXT alone fully supports the reference answer, and the "
    "question is clear enough to have that one answer."
)
_CHECK_UNANSWERABLE = (
    "These are the passages of the regulations most likely to answer the question. "
    "Set ok=true only if NONE of them answers it."
)


class LLMDrafter:
    """Drafts and verifies with `chat_model` (never the Judge's model)."""

    def __init__(self) -> None:
        model = get_chat_model(max_tokens=16_000)
        self._draft: Any = model.with_structured_output(Draft, method="json_schema")
        self._verify: Any = model.with_structured_output(Verification, method="json_schema")

    def draft(self, seed: Seed, context: str) -> Draft:
        prompt = _DRAFT_PROMPT.format(instruction=_INSTRUCTIONS[seed.category], context=context)
        result: Draft = self._draft.invoke(prompt)
        return result

    def verify(self, seed: Seed, draft: Draft, context: str) -> Verification:
        check = _CHECK_UNANSWERABLE if seed.category == "unanswerable" else _CHECK_ANSWERABLE
        result: Verification = self._verify.invoke(
            _VERIFY_PROMPT.format(
                question=draft.question,
                reference_answer=draft.reference_answer,
                context=context or "(no passages found)",
                check=check,
            )
        )
        return result
