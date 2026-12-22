"""Shared test data for the eval tests: a tiny Corpus, a tiny Gold set and a fake Judge."""

import pytest
from fakes import FakeJudge

from ragulation.eval.gold import FingerprintedUnit, GoldQuestion, GoldSet
from ragulation.ingest.models import Unit


def _unit(unit_id: str, text: str) -> Unit:
    regulation = "AIA" if unit_id.startswith("AIA") else "GDPR"
    return Unit(id=unit_id, regulation=regulation, kind="article", label="1", text=text)


@pytest.fixture
def units() -> dict[str, Unit]:
    items = [
        _unit("AIA.Art5", "Emotion recognition in the workplace is prohibited."),
        _unit("GDPR.Art9", "Processing of biometric data is prohibited, with exceptions."),
    ]
    return {unit.id: unit for unit in items}


def _fp(unit_id: str) -> FingerprintedUnit:
    return FingerprintedUnit(unit_id=unit_id, fingerprint="0" * 64)


@pytest.fixture
def gold() -> GoldSet:
    return GoldSet(
        corpus_hashes={"AIA": "a", "GDPR": "g"},
        model="anthropic:claude-opus-5-5",
        seed=42,
        generated_at="2026-12-22T00:00:00Z",
        questions=[
            GoldQuestion(
                id="lookup-001",
                category="lookup",
                question="Is emotion recognition at work allowed?",
                reference_answer="No, it is prohibited.",
                expected_units=[_fp("AIA.Art5")],
            ),
            GoldQuestion(
                id="cross-regulation-001",
                category="cross-regulation",
                question="Can an employer process biometric data to recognise emotions?",
                reference_answer="No: AIA Art. 5 bans it and GDPR Art. 9 restricts biometric data.",
                expected_units=[_fp("AIA.Art5"), _fp("GDPR.Art9")],
            ),
            GoldQuestion(
                id="unanswerable-001",
                category="unanswerable",
                question="What is the fine in euros for this in Germany?",
                reference_answer="The Corpus does not say.",
            ),
        ],
    )


@pytest.fixture
def judge() -> FakeJudge:
    return FakeJudge()
