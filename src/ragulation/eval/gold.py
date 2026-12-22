"""The Gold set: its file format, fingerprints, and loading/saving.

The Gold set lives in `evals/gold/gold.json` and is committed to git, like
the processed Corpus. Every pipeline is measured against this one file.
See ADR 0003 for why it is LLM-generated and how it is kept trustworthy.
"""

import hashlib
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from ragulation.ingest.corpus import Corpus, full_text
from ragulation.ingest.models import Unit, UnitId

# Bump this whenever the JSON shape of `gold.json` changes.
GOLD_SCHEMA_VERSION = 1

# The four Question categories (see GLOSSARY.md).
Category = Literal["lookup", "multi-hop", "cross-regulation", "unanswerable"]
CATEGORIES: tuple[Category, ...] = ("lookup", "multi-hop", "cross-regulation", "unanswerable")

# Curly quotes in the legal text -> straight ones. `str.maketrans` builds a
# character-for-character lookup table for `str.translate`.
_QUOTES = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"'})


def normalize_text(text: str) -> str:
    """Collapse all whitespace to single spaces and straighten quotes.

    A parser fix that only changes spacing or quote style then leaves the
    fingerprint alone, so it doesn't look like a real text change.
    """
    return re.sub(r"\s+", " ", text.translate(_QUOTES)).strip()


def fingerprint(unit_id: str, units: dict[str, Unit]) -> str:
    """SHA-256 of a Unit's normalized *full* text (the Unit plus all its children).

    Using the full text means a change to a Point also changes the fingerprint
    of the Paragraph and Article above it.
    """
    text = normalize_text(full_text(unit_id, units))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class FingerprintedUnit(BaseModel):
    """A Unit ID plus the fingerprint of its text when the question was made."""

    unit_id: UnitId
    fingerprint: str


class GoldQuestion(BaseModel):
    id: str  # e.g. "lookup-001"
    version: int = 1  # goes up when the question is redrafted
    category: Category
    question: str
    reference_answer: str
    expected_units: list[FingerprintedUnit] = Field(default_factory=list)
    seed_units: list[FingerprintedUnit] = Field(default_factory=list)
    origin: Literal["llm", "handwritten"] = "llm"
    reviewed: bool = False

    @property
    def expected_ids(self) -> list[str]:
        """Just the IDs. `@property` lets callers write `q.expected_ids`, no `()`."""
        return [unit.unit_id for unit in self.expected_units]


class GoldSet(BaseModel):
    """The contents of `evals/gold/gold.json`."""

    schema_version: int = GOLD_SCHEMA_VERSION
    # The Manifest's sha256 per Regulation, e.g. {"AIA": "ab12...", "GDPR": "cd34..."}.
    # `eval run` refuses to score against a Corpus built from other source text.
    corpus_hashes: dict[str, str]
    model: str
    seed: int
    generated_at: str  # ISO 8601, UTC
    questions: list[GoldQuestion]


def gold_path(evals_dir: Path) -> Path:
    return evals_dir / "gold" / "gold.json"


def corpus_hashes(corpus: Corpus) -> dict[str, str]:
    # A "dict comprehension": like `Object.fromEntries(sources.map(s => [s.regulation, s.sha256]))`.
    return {source.regulation: source.sha256 for source in corpus.manifest.sources}


def save_gold(gold: GoldSet, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(gold.model_dump_json(indent=2) + "\n")


def load_gold(path: Path) -> GoldSet:
    return GoldSet.model_validate_json(path.read_text())


def check_matches_corpus(gold: GoldSet, corpus: Corpus) -> None:
    """Raise if the Gold set was built against a different Corpus."""
    if gold.corpus_hashes != corpus_hashes(corpus):
        raise ValueError(
            "The Gold set was generated from a different Corpus than the one in "
            "data/processed/. Its Unit IDs may no longer mean the same thing. "
            "Regenerate it with `ragulation eval generate --force`."
        )
