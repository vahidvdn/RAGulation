"""Build, save and load the processed Corpus.

`build_corpus` is the offline half of ingestion: raw HTML in `data/raw/` ->
Units and Cross-references in `data/processed/`. `load_corpus` reads them back
for tests and, later, for the pipelines.
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path

from ragulation.ingest.crossrefs import extract_cross_references
from ragulation.ingest.models import (
    CrossReference,
    EdgesFile,
    Manifest,
    Regulation,
    RegulationFile,
    Unit,
    is_external_id,
)
from ragulation.ingest.parse import parse_regulation

MANIFEST_FILE = "manifest.json"
EDGES_FILE = "edges.json"


def raw_html_path(raw_dir: Path, regulation: Regulation) -> Path:
    return raw_dir / f"{regulation.lower()}.html"


def units_path(processed_dir: Path, regulation: Regulation) -> Path:
    return processed_dir / f"{regulation.lower()}.json"


# `@dataclass` generates `__init__` (and friends) from the annotated fields:
# a lightweight typed record, like a TS interface plus a constructor.
@dataclass
class Corpus:
    manifest: Manifest
    unit_list: list[Unit]  # in document order
    units: dict[str, Unit]  # the same Units, looked up by ID
    edges: list[CrossReference]


def build_corpus(raw_dir: Path, processed_dir: Path) -> Corpus:
    """Parse the raw HTML named in the Manifest and write the processed JSON files."""
    manifest = Manifest.model_validate_json((processed_dir / MANIFEST_FILE).read_text())

    unit_list: list[Unit] = []
    for source in manifest.sources:
        html = raw_html_path(raw_dir, source.regulation).read_bytes()
        if hashlib.sha256(html).hexdigest() != source.sha256:
            raise ValueError(
                f"{source.regulation}: raw HTML doesn't match the Manifest hash. "
                "Run `ragulation ingest fetch` again."
            )
        units = parse_regulation(html.decode("utf-8"), source.regulation)
        units_path(processed_dir, source.regulation).write_text(
            RegulationFile(regulation=source.regulation, units=units).model_dump_json(indent=2)
            + "\n"
        )
        unit_list.extend(units)

    units_by_id = {unit.id: unit for unit in unit_list}
    edges = _check_targets(_extract_all(unit_list), units_by_id)
    (processed_dir / EDGES_FILE).write_text(EdgesFile(edges=edges).model_dump_json(indent=2) + "\n")
    return Corpus(manifest, unit_list, units_by_id, edges)


def load_corpus(processed_dir: Path) -> Corpus:
    manifest = Manifest.model_validate_json((processed_dir / MANIFEST_FILE).read_text())
    unit_list: list[Unit] = []
    for source in manifest.sources:
        text = units_path(processed_dir, source.regulation).read_text()
        unit_list.extend(RegulationFile.model_validate_json(text).units)
    edges = EdgesFile.model_validate_json((processed_dir / EDGES_FILE).read_text()).edges
    return Corpus(manifest, unit_list, {unit.id: unit for unit in unit_list}, edges)


def full_text(unit_id: str, units: dict[str, Unit]) -> str:
    """A Unit's complete text: its heading, its own text, then all its children's."""
    unit = units[unit_id]
    lines = [_first_line(unit)]
    lines += [full_text(child_id, units) for child_id in unit.children]
    return "\n".join(line for line in lines if line)


def _first_line(unit: Unit) -> str:
    """How the Unit reads in the legal text: 'Article 5 - Heading', '1. ...', '(a) ...'."""
    titled = {
        "chapter": "Chapter",
        "section": "Section",
        "article": "Article",
        "annex": "Annex",
    }
    if unit.kind == "regulation":
        return unit.heading or ""
    if unit.kind in titled:
        title = f"{titled[unit.kind]} {unit.label}"
        if unit.heading:
            title += f" - {unit.heading}"
        return "\n".join(part for part in (title, unit.text) if part)
    if unit.kind == "paragraph" or (".Annex" in unit.id and str(unit.label).isdigit()):
        marker = f"{unit.label}."  # "1." for Paragraphs and numbered Annex points
    else:
        marker = f"({unit.label})"  # "(a)" for Points, "(27)" for Recitals
    body = " ".join(part for part in (unit.heading, unit.text) if part)
    return f"{marker} {body}"


def _extract_all(units: list[Unit]) -> list[CrossReference]:
    edges: list[CrossReference] = []
    for unit in units:
        # Headings count too: "Article 7 - Amendments to Annex III" names Annex III.
        text = "\n".join(part for part in (unit.heading, unit.text) if part)
        edges.extend(extract_cross_references(text, unit.id))
    return edges


def _check_targets(edges: list[CrossReference], units: dict[str, Unit]) -> list[CrossReference]:
    """Mark edges whose target doesn't exist as unresolved, instead of dropping them.

    The extractor works on text alone, so it can produce plausible IDs that
    don't exist (e.g. "paragraph 3" inside an article that amends another act).
    """
    checked: list[CrossReference] = []
    for edge in edges:
        target = edge.target_id
        if target is not None and target not in units and not is_external_id(target):
            # `model_copy(update=...)` returns a changed copy, like `{...edge, resolved: false}`.
            edge = edge.model_copy(update={"target_id": None, "resolved": False})
        checked.append(edge)
    return checked
