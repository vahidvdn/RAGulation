import pytest
from pydantic import ValidationError

from ragulation.pipelines import Citation


@pytest.mark.parametrize(
    "unit_id",
    [
        "AIA",
        "GDPR",
        "AIA.ChIII",
        "AIA.ChIII.Sec2",
        "AIA.Art5",
        "AIA.Art6.2",
        "AIA.Art5.1.f",
        "AIA.Art5.1.h.i",
        "GDPR.Art4.1",
        "GDPR.Art4.16.a",
        "AIA.Rec27",
        "AIA.AnnexIII",
        "AIA.AnnexIII.1.a",
        "AIA.AnnexVIII.SecA",
        "AIA.AnnexVIII.SecA.1",
        "AIA.AnnexVII.3.1",
    ],
)
def test_citation_accepts_ids_from_the_grammar(unit_id: str) -> None:
    assert Citation(unit_id=unit_id).unit_id == unit_id


@pytest.mark.parametrize(
    "unit_id",
    [
        "",
        "Art 6",  # no regulation prefix
        "aia.Art6",  # regulation code is upper case
        "AIA.Article6",
        "AIA.Art6(2)",  # legal-text notation, not a Unit ID
        "AIA.Art6.",
        "AIA.Ch3",  # chapters use Roman numerals
        "AIA.Annex3",  # annexes use Roman numerals
        "DSA.Art1",  # not in the corpus
        "EXT.32016L0680",  # external acts are not citable Units
    ],
)
def test_citation_rejects_malformed_ids(unit_id: str) -> None:
    with pytest.raises(ValidationError):
        Citation(unit_id=unit_id)
