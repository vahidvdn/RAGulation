"""Fingerprints of a Unit's full text, stored in the Gold set for later repair."""

from ragulation.eval.gold import fingerprint, normalize_text
from ragulation.ingest.models import Unit


def _article(
    point_text: str, paragraph_text: str = "The following practices are prohibited:"
) -> dict[str, Unit]:
    units = [
        Unit(id="AIA.Art5", regulation="AIA", kind="article", label="5", children=["AIA.Art5.1"]),
        Unit(
            id="AIA.Art5.1",
            regulation="AIA",
            kind="paragraph",
            label="1",
            text=paragraph_text,
            parent_id="AIA.Art5",
            children=["AIA.Art5.1.f"],
        ),
        Unit(
            id="AIA.Art5.1.f",
            regulation="AIA",
            kind="point",
            label="f",
            text=point_text,
            parent_id="AIA.Art5.1",
        ),
    ]
    return {unit.id: unit for unit in units}


def test_normalize_collapses_whitespace_and_straightens_quotes() -> None:
    text = "  \u2018AI system\u2019  means\n\na \u201cmachine\u201d  "
    assert normalize_text(text) == "'AI system' means a \"machine\""


def test_whitespace_and_quote_changes_keep_the_fingerprint() -> None:
    before = _article("inferring \u2018emotions\u2019 of a natural person")
    after = _article("inferring  'emotions'\n of a natural person")
    assert fingerprint("AIA.Art5.1.f", before) == fingerprint("AIA.Art5.1.f", after)


def test_a_changed_child_changes_the_parent_fingerprint() -> None:
    before = _article("inferring emotions of a natural person")
    after = _article("inferring emotions of a natural person in the workplace")
    # The Paragraph's own text is identical; only its Point changed.
    assert before["AIA.Art5.1"].text == after["AIA.Art5.1"].text
    assert fingerprint("AIA.Art5.1", before) != fingerprint("AIA.Art5.1", after)


def test_fingerprint_is_a_sha256_hex_digest() -> None:
    value = fingerprint("AIA.Art5", _article("anything"))
    assert len(value) == 64
    assert all(ch in "0123456789abcdef" for ch in value)
