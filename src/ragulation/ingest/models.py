"""The shapes of the Corpus: Units, Cross-references and the Manifest.

Every model is a Pydantic `BaseModel`. Think of each one as a zod schema and
its inferred TypeScript type in one: it declares the fields *and* validates
them when an object is created or read back from JSON.

The Unit ID grammar is documented in `docs/adr/0001-unit-id-grammar.md`.
"""

import re
from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints

# Bump this whenever the JSON shape of the processed corpus changes.
SCHEMA_VERSION = 1

# `Literal[...]` is like a TS string-literal union: "AIA" | "GDPR".
Regulation = Literal["AIA", "GDPR"]

# --- Unit ID grammar (ADR 0001) ---------------------------------------------
# These are plain regex fragments, glued together below. `r"..."` is a "raw"
# string: backslashes are kept as-is, which keeps regexes readable.
_ROMAN = r"[IVXLC]+"  # Chapter and Annex numbers: III, XIII
_SEGMENT = r"(?:[0-9]+|[a-z]+)"  # Paragraph or Point label: 2, f, i, aa
UNIT_ID_PATTERN = (
    r"^(?:AIA|GDPR)"
    r"(?:"
    rf"\.Ch{_ROMAN}(?:\.Sec[0-9]+)?"  # Chapter, optionally a Section in it
    rf"|\.Art[0-9]+(?:\.{_SEGMENT})*"  # Article, then Paragraphs / Points
    r"|\.Rec[0-9]+"  # Recital
    rf"|\.Annex{_ROMAN}(?:\.Sec[A-Z0-9]+)?(?:\.{_SEGMENT})*"  # Annex
    r")?$"
)
EXTERNAL_ID_PATTERN = r"^EXT\.[0-9]{5}[A-Z][0-9]{4}$"  # EXT.{CELEX}, e.g. EXT.32016L0680

# `Annotated[str, ...]` attaches validation rules to a plain `str` type. Pydantic
# checks the pattern whenever a model field of this type is set.
UnitId = Annotated[str, StringConstraints(pattern=UNIT_ID_PATTERN)]


def is_unit_id(value: str) -> bool:
    return re.fullmatch(UNIT_ID_PATTERN, value) is not None


def is_external_id(value: str) -> bool:
    return re.fullmatch(EXTERNAL_ID_PATTERN, value) is not None


UnitKind = Literal[
    "regulation",
    "chapter",
    "section",
    "article",
    "paragraph",
    "point",
    "definition",  # a Point that defines a term (AIA Art. 3, GDPR Art. 4)
    "recital",
    "annex",
]


class Unit(BaseModel):
    """One addressable piece of a Regulation. Units form a tree via `parent_id`."""

    id: UnitId
    regulation: Regulation
    kind: UnitKind
    # The number or letter as printed in the text: "5", "2", "f", "III", "A".
    label: str | None = None
    heading: str | None = None
    # Only this Unit's own words. Children's text lives on the children;
    # `ragulation.ingest.corpus.full_text` stitches the subtree back together.
    text: str = ""
    parent_id: UnitId | None = None
    # `Field(default_factory=list)` builds a fresh list for each Unit. In plain
    # Python a `= []` default is one shared list, a classic bug; this habit avoids it.
    children: list[UnitId] = Field(default_factory=list)
    binding: bool = True
    term: str | None = None  # only set on definitions, e.g. "AI system"


class CrossReference(BaseModel):
    """A place where one Unit's text names another Unit or an external act."""

    source_id: UnitId
    # A Unit ID, an `EXT.{CELEX}` ID, or None when it could not be resolved.
    target_id: str | None
    matched_text: str
    resolved: bool


class Source(BaseModel):
    regulation: Regulation
    celex: str
    url: str
    fetched_at: str  # ISO 8601 timestamp, UTC
    sha256: str


class Manifest(BaseModel):
    """Exactly which source text the Corpus was built from."""

    schema_version: int = SCHEMA_VERSION
    sources: list[Source]


class RegulationFile(BaseModel):
    """The contents of `data/processed/aia.json` and `gdpr.json`."""

    schema_version: int = SCHEMA_VERSION
    regulation: Regulation
    units: list[Unit]


class EdgesFile(BaseModel):
    """The contents of `data/processed/edges.json`."""

    schema_version: int = SCHEMA_VERSION
    edges: list[CrossReference]
