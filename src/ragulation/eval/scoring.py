"""Citation scoring (ADR 0002).

Two scores, because pipelines retrieve at different levels of detail:

- **Strict**: compares Unit IDs as written. A cited Unit is a *Citation hit*
  if it is an Expected Unit or lies inside one. Citing something broader than
  expected (`AIA.Art5` for `AIA.Art5.1.f`) is not a hit.
- **Article-level**: first raises every Unit ID to its Article, Recital or
  Annex (`AIA.Art5.1.f` -> `AIA.Art5`), then compares the two sets exactly.

Everything here is a pure function: no LLM, no files, easy to test.
"""

from dataclasses import dataclass

# Bump this whenever a scoring rule changes, so old and new Runs aren't
# compared by mistake. It is written into every results file.
SCORING_VERSION = 1


# `frozen=True` makes instances read-only (like `Readonly<...>` in TS), and
# dataclasses compare by value, so tests can use `==` on them.
@dataclass(frozen=True)
class CitationScores:
    strict_precision: float
    strict_recall: float
    article_precision: float
    article_recall: float


def to_article_level(unit_id: str) -> str:
    """`AIA.Art5.1.f` -> `AIA.Art5`, `AIA.AnnexIII.1.a` -> `AIA.AnnexIII`.

    The first two segments of a Unit ID are the Regulation and the Article,
    Recital or Annex (ADR 0001), so we keep just those.
    """
    return ".".join(unit_id.split(".")[:2])


def is_within(cited: str, expected: str) -> bool:
    """True if `cited` is `expected` or a Unit inside it.

    The trailing dot matters: `AIA.Art50` must not count as inside `AIA.Art5`.
    """
    return cited == expected or cited.startswith(expected + ".")


def score_citations(cited: list[str], expected: list[str]) -> CitationScores:
    """Strict and Article-level precision and recall of one answer's citations."""
    strict_precision, strict_recall = _precision_recall(set(cited), set(expected))
    article_precision, article_recall = _precision_recall(
        # A "set comprehension": like `new Set(cited.map(toArticleLevel))`.
        {to_article_level(unit_id) for unit_id in cited},
        {to_article_level(unit_id) for unit_id in expected},
    )
    return CitationScores(strict_precision, strict_recall, article_precision, article_recall)


def _precision_recall(cited: set[str], expected: set[str]) -> tuple[float, float]:
    if not cited or not expected:
        return 0.0, 0.0
    # `sum(<booleans>)` counts the True values: True is 1, False is 0.
    hits = sum(any(is_within(c, e) for e in expected) for c in cited)
    found = sum(any(is_within(c, e) for c in cited) for e in expected)
    return hits / len(cited), found / len(expected)
