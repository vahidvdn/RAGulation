"""Citation scoring (ADR 0002): Strict and Article-level precision and recall."""

import pytest

from ragulation.eval.scoring import CitationScores, score_citations, to_article_level


@pytest.mark.parametrize(
    ("unit_id", "expected"),
    [
        ("AIA.Art5.1.f", "AIA.Art5"),
        ("AIA.Art5", "AIA.Art5"),
        ("GDPR.Art4.1", "GDPR.Art4"),
        ("AIA.Rec27", "AIA.Rec27"),
        ("AIA.AnnexIII.1.a", "AIA.AnnexIII"),
        ("AIA.AnnexVIII.SecA", "AIA.AnnexVIII"),
    ],
)
def test_article_level_raises_to_article_recital_or_annex(unit_id: str, expected: str) -> None:
    assert to_article_level(unit_id) == expected


@pytest.mark.parametrize(
    ("cited", "expected", "scores"),
    [
        # Exactly right.
        (["AIA.Art5.1.f"], ["AIA.Art5.1.f"], CitationScores(1.0, 1.0, 1.0, 1.0)),
        # More precise than expected is a Citation hit.
        (["AIA.Art5.1.f"], ["AIA.Art5.1"], CitationScores(1.0, 1.0, 1.0, 1.0)),
        # Broader than expected is not a hit, but is right at Article level.
        (["AIA.Art5"], ["AIA.Art5.1.f"], CitationScores(0.0, 0.0, 1.0, 1.0)),
        # "Art5" must not swallow "Art50".
        (["AIA.Art50"], ["AIA.Art5"], CitationScores(0.0, 0.0, 0.0, 0.0)),
        # One right, one wrong: half precision, full recall.
        (["GDPR.Art6.1.a", "GDPR.Art9"], ["GDPR.Art6.1.a"], CitationScores(0.5, 1.0, 0.5, 1.0)),
        # Two expected, one found.
        (["AIA.Art10.2"], ["AIA.Art10.2", "GDPR.Art9.2"], CitationScores(1.0, 0.5, 1.0, 0.5)),
        # Two Points of the same Article collapse to one Article.
        (["AIA.Art5.1.a", "AIA.Art5.1.b"], ["AIA.Art5.1.c"], CitationScores(0.0, 0.0, 1.0, 1.0)),
        # No citations at all.
        ([], ["AIA.Art5"], CitationScores(0.0, 0.0, 0.0, 0.0)),
    ],
)
def test_score_citations(cited: list[str], expected: list[str], scores: CitationScores) -> None:
    assert score_citations(cited, expected) == scores
