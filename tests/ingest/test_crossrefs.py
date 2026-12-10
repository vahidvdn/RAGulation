"""Cross-reference extraction: legal text + the Unit it sits in -> edges.

Every case is a phrasing taken from the real AI Act or GDPR text.
"""

import pytest

from ragulation.ingest.crossrefs import extract_cross_references


def targets(text: str, source_id: str) -> list[str | None]:
    return [edge.target_id for edge in extract_cross_references(text, source_id)]


@pytest.mark.parametrize(
    ("text", "source_id", "expected"),
    [
        ("in accordance with Article 97", "AIA.Art6.6", ["AIA.Art97"]),
        ("referred to in Article 6(2)", "AIA.Art7.1", ["AIA.Art6.2"]),
        ("in Article 90(1), point (a)", "AIA.Art91.1", ["AIA.Art90.1.a"]),
        (
            "objectives referred to in Article 5(1), first subparagraph, point (h)",
            "AIA.Art26.10",
            ["AIA.Art5.1.h"],
        ),
        ("under point (b) of Article 6(1)", "AIA.Art10.5", ["AIA.Art6.1.b"]),
        ("point (c) or (e) of Article 6(1)", "GDPR.Art21.1", ["GDPR.Art6.1.c", "GDPR.Art6.1.e"]),
        ("Article 22(1) and (4)", "GDPR.Art13.2", ["GDPR.Art22.1", "GDPR.Art22.4"]),
    ],
)
def test_article_references(text: str, source_id: str, expected: list[str]) -> None:
    assert targets(text, source_id) == expected


@pytest.mark.parametrize(
    ("text", "source_id", "expected"),
    [
        ("Articles 42 and 43", "AIA.Art8.1", ["AIA.Art42", "AIA.Art43"]),
        ("Articles 91 to 94", "AIA.Art88.1", ["AIA.Art91", "AIA.Art92", "AIA.Art93", "AIA.Art94"]),
        (
            "Articles 9, 10 and 11",
            "AIA.Art16.a",
            ["AIA.Art9", "AIA.Art10", "AIA.Art11"],
        ),
    ],
)
def test_article_lists_and_ranges_expand(text: str, source_id: str, expected: list[str]) -> None:
    assert targets(text, source_id) == expected


def test_each_edge_keeps_the_text_it_matched() -> None:
    [edge] = extract_cross_references(
        "as set out in Article 5(1), first subparagraph, point (h);", "AIA.Art26.10"
    )
    assert edge.matched_text == "Article 5(1), first subparagraph, point (h)"
    assert edge.source_id == "AIA.Art26.10"
    assert edge.resolved is True


@pytest.mark.parametrize(
    ("text", "source_id", "expected"),
    [
        ("referred to in paragraph 1", "AIA.Art6.2", ["AIA.Art6.1"]),
        ("paragraph 2 of this Article", "AIA.Art50.5", ["AIA.Art50.2"]),
        ("paragraphs 1 to 3", "AIA.Art9.9", ["AIA.Art9.1", "AIA.Art9.2", "AIA.Art9.3"]),
        (
            "paragraph 1, first subparagraph, point (h)",
            "AIA.Art5.2",
            ["AIA.Art5.1.h"],
        ),
        ("point (c) and (e) of paragraph 1", "GDPR.Art6.3", ["GDPR.Art6.1.c", "GDPR.Art6.1.e"]),
        ("Point (f) of the first subparagraph", "GDPR.Art6.1", ["GDPR.Art6.1.f"]),
        ("the conditions set out in this Article", "AIA.Art6.3.d", ["AIA.Art6"]),
        ("under point (a)", "AIA.Art5.2", ["AIA.Art5.2.a"]),
    ],
)
def test_relative_references_resolve_against_the_source(
    text: str, source_id: str, expected: list[str]
) -> None:
    assert targets(text, source_id) == expected


@pytest.mark.parametrize(
    ("text", "source_id", "expected"),
    [
        ("referred to in Annex III", "AIA.Art6.2", ["AIA.AnnexIII"]),
        ("Annexes VI and VII", "AIA.Art43.1", ["AIA.AnnexVI", "AIA.AnnexVII"]),
        ("listed in point 2 of Annex III", "AIA.Art6.3", ["AIA.AnnexIII.2"]),
        ("point 1 (a), of Annex III", "AIA.Art12.3", ["AIA.AnnexIII.1.a"]),
        ("Annex III, point 1", "AIA.Art26.10", ["AIA.AnnexIII.1"]),
        ("Section A of Annex VIII", "AIA.Art49.1", ["AIA.AnnexVIII.SecA"]),
        ("Chapter III, Section 2", "AIA.Art6.3", ["AIA.ChIII.Sec2"]),
        ("Chapter V, Sections 2 and 3", "AIA.Art55.1", ["AIA.ChV.Sec2", "AIA.ChV.Sec3"]),
    ],
)
def test_annex_and_chapter_references(text: str, source_id: str, expected: list[str]) -> None:
    assert targets(text, source_id) == expected


@pytest.mark.parametrize(
    ("text", "source_id", "expected"),
    [
        # The other Regulation in the corpus resolves to real Units.
        ("Regulation (EU) 2016/679", "AIA.Art2.7", ["GDPR"]),
        ("Article 9(1) of Regulation (EU) 2016/679", "AIA.Art10.5", ["GDPR.Art9.1"]),
        ("Article 4, point (1), of Regulation (EU) 2016/679", "AIA.Art3.37", ["GDPR.Art4.1"]),
        ("Article 9(2), point (g) of Regulation (EU) 2016/679", "AIA.Rec39", ["GDPR.Art9.2.g"]),
        # Acts outside the corpus become EXT.{CELEX} placeholders.
        ("Directive (EU) 2016/680", "AIA.Art2.7", ["EXT.32016L0680"]),
        ("Regulation (EU) 2019/1020", "AIA.Art74.1", ["EXT.32019R1020"]),
        ("Directive 95/46/EC", "GDPR.Art94.1", ["EXT.31995L0046"]),
        ("Regulation (EC) No 765/2008", "AIA.Art3.26", ["EXT.32008R0765"]),
        # year/number with a short number: not to be mistaken for number/year.
        ("Directive 2002/58/EC", "AIA.Art2.7", ["EXT.32002L0058"]),
        ("Directive (EU) 2016/97", "GDPR.Rec1", ["EXT.32016L0097"]),
        ("Directive 1999/5/EC", "AIA.Rec1", ["EXT.31999L0005"]),
        ("Articles 12 to 15 of Directive (EU) 2016/680", "AIA.Rec38", ["EXT.32016L0680"]),
        ("Chapter VI of Regulation (EU) 2016/679", "AIA.Art74.8", ["GDPR.ChVI"]),
        # The "of <act>" tail applies to every Article in the list.
        (
            "Article 6(4) and Article 9(2), point (g), of Regulation (EU) 2016/679",
            "AIA.Rec140",
            ["GDPR.Art6.4", "GDPR.Art9.2.g"],
        ),
    ],
)
def test_references_to_legal_acts(text: str, source_id: str, expected: list[str]) -> None:
    assert targets(text, source_id) == expected


def test_unresolvable_references_are_kept_not_dropped() -> None:
    [edge] = extract_cross_references("Chapter III, Section 2, of that Regulation", "AIA.Art6.1")
    assert edge.target_id is None
    assert edge.resolved is False
    assert edge.matched_text == "Chapter III, Section 2, of that Regulation"


def test_the_same_target_twice_gives_one_edge() -> None:
    text = "in accordance with Article 97. The delegated acts referred to in Article 97"
    assert targets(text, "AIA.Art6.6") == ["AIA.Art97"]


@pytest.mark.parametrize(
    "text",
    [
        "Article 16 TFEU",
        "Article 6(1) TEU",
        "Article 114 of the Treaty on the Functioning of the European Union",
        "Article 8 of the Charter",
        "Article 2 of the Annex to Commission Recommendation 2003/361/EC",
    ],
)
def test_treaty_and_charter_articles_are_not_corpus_articles(text: str) -> None:
    # "Article 16 TFEU" is not AIA.Art16; we have no ID for the Treaties, so unresolved.
    assert targets(text, "AIA.Rec3") == [None]
