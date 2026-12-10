"""Parser tests on small snippets cut from the real EUR-Lex pages (tests/fixtures/)."""

from pathlib import Path

import pytest

from ragulation.ingest.models import Unit
from ragulation.ingest.parse import parse_regulation

FIXTURES = Path(__file__).parent.parent / "fixtures"


# A pytest "fixture" is a reusable test input, injected by parameter name.
# `scope="module"` parses the file once for all tests in this file.
@pytest.fixture(scope="module")
def aia() -> dict[str, Unit]:
    html = (FIXTURES / "aia_excerpt.html").read_text(encoding="utf-8")
    return {unit.id: unit for unit in parse_regulation(html, "AIA")}


@pytest.fixture(scope="module")
def gdpr() -> dict[str, Unit]:
    html = (FIXTURES / "gdpr_excerpt.html").read_text(encoding="utf-8")
    return {unit.id: unit for unit in parse_regulation(html, "GDPR")}


def test_point_is_a_unit_with_its_own_text(aia: dict[str, Unit]) -> None:
    point = aia["AIA.Art5.1.f"]
    assert point.kind == "point"
    assert point.label == "f"
    assert point.parent_id == "AIA.Art5.1"
    assert point.text.startswith(
        "the placing on the market, the putting into service for this specific purpose, "
        "or the use of AI systems to infer emotions of a natural person"
    )


def test_sub_points_nest_under_their_point(aia: dict[str, Unit]) -> None:
    sub_point = aia["AIA.Art5.1.h.i"]
    assert sub_point.parent_id == "AIA.Art5.1.h"
    assert sub_point.text.startswith("the targeted search for specific victims of abduction")


def test_paragraph_keeps_only_its_own_text_without_the_number(aia: dict[str, Unit]) -> None:
    paragraph = aia["AIA.Art5.1"]
    assert paragraph.kind == "paragraph"
    assert paragraph.text.startswith("The following AI practices shall be prohibited:")
    assert "subliminal techniques" not in paragraph.text  # that's in point (a)
    assert paragraph.children[:8] == [f"AIA.Art5.1.{letter}" for letter in "abcdefgh"]


def test_articles_sit_under_their_chapter_or_section(aia: dict[str, Unit]) -> None:
    assert aia["AIA.Art5"].heading == "Prohibited AI practices"
    assert aia["AIA.Art5"].parent_id == "AIA.ChII"
    assert aia["AIA.ChII"].heading == "PROHIBITED AI PRACTICES"
    assert aia["AIA.Art6"].parent_id == "AIA.ChIII.Sec1"
    assert aia["AIA.ChIII.Sec1"].heading == "Classification of AI systems as high-risk"
    assert aia["AIA.ChIII.Sec1"].parent_id == "AIA.ChIII"
    assert aia["AIA.ChIII"].parent_id == "AIA"


def test_definitions_carry_their_term(aia: dict[str, Unit], gdpr: dict[str, Unit]) -> None:
    assert aia["AIA.Art3.1"].kind == "definition"
    assert aia["AIA.Art3.1"].term == "AI system"
    assert gdpr["GDPR.Art4.1"].term == "personal data"
    assert gdpr["GDPR.Art4.11"].term == "consent"
    # A Point *inside* a definition is an ordinary Point.
    assert gdpr["GDPR.Art4.16.a"].kind == "point"
    assert gdpr["GDPR.Art4.16.a"].term is None


def test_unnumbered_paragraph_gets_no_id_segment(gdpr: dict[str, Unit]) -> None:
    article = gdpr["GDPR.Art4"]
    assert article.text == "For the purposes of this Regulation:"
    assert gdpr["GDPR.Art4.1"].parent_id == "GDPR.Art4"


def test_subparagraph_after_a_list_stays_in_its_paragraph(gdpr: dict[str, Unit]) -> None:
    assert gdpr["GDPR.Art6.1.a"].text.startswith("the data subject has given consent")
    assert "Point (f) of the first subparagraph shall not apply" in gdpr["GDPR.Art6.1"].text


def test_recitals_are_non_binding(aia: dict[str, Unit]) -> None:
    recital = aia["AIA.Rec27"]
    assert recital.kind == "recital"
    assert recital.binding is False
    assert recital.text.startswith("While the risk-based approach is the basis")
    assert aia["AIA.Art5"].binding is True


def test_annex_points(aia: dict[str, Unit]) -> None:
    annex = aia["AIA.AnnexIII"]
    assert annex.heading == "High-risk AI systems referred to in Article 6(2)"
    assert annex.binding is True
    assert aia["AIA.AnnexIII.1"].text.startswith("Biometrics")
    assert aia["AIA.AnnexIII.1.a"].text.startswith("remote biometric identification systems.")


def test_annex_sections(aia: dict[str, Unit]) -> None:
    section = aia["AIA.AnnexVIII.SecA"]
    assert section.kind == "section"
    assert section.heading is not None
    assert section.heading.startswith("Information to be submitted by providers")
    assert (
        aia["AIA.AnnexVIII.SecA.1"].text == "The name, address and contact details of the provider;"
    )


def test_annex_numbered_headings_hold_their_sub_points(aia: dict[str, Unit]) -> None:
    assert aia["AIA.AnnexVII.3"].heading == "Quality management system"
    assert aia["AIA.AnnexVII.3.1"].parent_id == "AIA.AnnexVII.3"
    assert aia["AIA.AnnexVII.3.1"].text.startswith("The application of the provider shall include")
