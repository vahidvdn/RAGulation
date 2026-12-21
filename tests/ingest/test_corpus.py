"""Offline checks over the committed corpus in data/processed/.

These read the real, full Corpus, so they catch quirks of the complete EUR-Lex
pages that the small parser fixtures can't. Rebuild with `ragulation ingest build`.
"""

from collections import Counter
from pathlib import Path

import pytest

from ragulation.ingest.corpus import Corpus, full_text, load_corpus
from ragulation.ingest.models import SCHEMA_VERSION, is_external_id, is_unit_id

PROCESSED = Path(__file__).parent.parent.parent / "data" / "processed"


@pytest.fixture(scope="module")
def corpus() -> Corpus:
    return load_corpus(PROCESSED)


def test_counts_match_the_official_texts(corpus: Corpus) -> None:
    kinds = Counter((unit.regulation, unit.kind) for unit in corpus.units.values())
    assert kinds["AIA", "article"] == 113
    assert kinds["AIA", "recital"] == 180
    assert kinds["AIA", "annex"] == 13
    assert kinds["GDPR", "article"] == 99
    assert kinds["GDPR", "recital"] == 173
    assert kinds["AIA", "definition"] == 68
    assert kinds["GDPR", "definition"] == 26


def test_every_unit_id_is_valid_and_unique(corpus: Corpus) -> None:
    ids = [unit.id for unit in corpus.unit_list]
    assert len(ids) == len(set(ids))
    assert all(is_unit_id(unit_id) for unit_id in ids)


def test_tree_links_are_consistent(corpus: Corpus) -> None:
    for unit in corpus.units.values():
        if unit.parent_id is not None:
            assert unit.id in corpus.units[unit.parent_id].children
        for child_id in unit.children:
            assert corpus.units[child_id].parent_id == unit.id


@pytest.mark.parametrize(
    ("unit_id", "expected_start"),
    [
        ("AIA.Art5.1.f", "the placing on the market, the putting into service for this specific"),
        ("AIA.Art5.1.h.i", "the targeted search for specific victims of abduction"),
        # The legal text quotes defined terms with curly quotes.
        ("GDPR.Art4.1", "‘personal data’ means any information relating to an"),  # noqa: RUF001
        ("GDPR.Art6.1.a", "the data subject has given consent to the processing"),
        ("AIA.AnnexIII.1.a", "remote biometric identification systems."),
        ("AIA.Rec27", "While the risk-based approach is the basis"),
    ],
)
def test_spot_checks_match_the_source(corpus: Corpus, unit_id: str, expected_start: str) -> None:
    assert corpus.units[unit_id].text.startswith(expected_start)


def test_definitions(corpus: Corpus) -> None:
    assert corpus.units["GDPR.Art4.1"].kind == "definition"
    assert corpus.units["GDPR.Art4.1"].term == "personal data"
    assert corpus.units["AIA.Art3.1"].term == "AI system"


def test_edges_point_at_real_units(corpus: Corpus) -> None:
    assert corpus.edges, "expected cross-references"
    for edge in corpus.edges:
        assert edge.source_id in corpus.units
        if edge.resolved:
            assert edge.target_id is not None
            assert edge.target_id in corpus.units or is_external_id(edge.target_id)
        else:
            assert edge.target_id is None


def test_known_edges_exist(corpus: Corpus) -> None:
    pairs = {(edge.source_id, edge.target_id) for edge in corpus.edges}
    assert ("AIA.Art6.2", "AIA.AnnexIII") in pairs
    assert ("AIA.Art6.2", "AIA.Art6.1") in pairs  # "referred to in paragraph 1"
    assert any(target == "GDPR" or str(target).startswith("GDPR.") for _, target in pairs)
    assert any(str(target).startswith("EXT.") for _, target in pairs)


def test_full_text_stitches_the_subtree_back_together(corpus: Corpus) -> None:
    text = full_text("AIA.Art5", corpus.units)
    assert text.startswith("Article 5 - Prohibited AI practices")
    assert "1. The following AI practices shall be prohibited:" in text
    assert "(f) the placing on the market" in text
    assert "(i) the targeted search for specific victims" in text


def test_manifest_records_both_sources(corpus: Corpus) -> None:
    assert corpus.manifest.schema_version == SCHEMA_VERSION
    assert {source.celex for source in corpus.manifest.sources} == {"32024R1689", "32016R0679"}
    assert all(len(source.sha256) == 64 for source in corpus.manifest.sources)
