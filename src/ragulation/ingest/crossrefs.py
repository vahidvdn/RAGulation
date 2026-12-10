"""Find Cross-references in legal text with regular expressions (no LLM).

`extract_cross_references(text, source_id)` returns one `CrossReference` per
Unit the text names. Relative phrases ("paragraph 2", "this Article") are
resolved against `source_id`, the Unit the text belongs to.

How it works: a list of patterns is tried in priority order, most specific
first. Once a pattern matches a stretch of text, that stretch is "used up", so
a shorter pattern can't match inside it again. For example, "Article 9(1) of
Regulation (EU) 2016/679" must yield one edge to `GDPR.Art9.1`, not a second
edge to the GDPR as a whole.

Resolution here is purely textual: it doesn't know which Units exist. The
corpus build step later marks edges whose target doesn't exist as unresolved.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass

from ragulation.ingest.models import CrossReference

# --- Regex building blocks -----------------------------------------------------
# Joined into bigger patterns below with f-strings. `(?:...)` is a group that
# doesn't capture; `(?P<name>...)` captures under a name, read as `match["name"]`.

_SEP = r"(?:,?\s+(?:and|or|to)\s+|,\s*)"  # list separators: ", " " and " " or " " to "
_POINT = r"\((?:[a-z]+|\d+)\)"  # (a)  (iv)  (8)
_POINTS = rf"{_POINT}(?:{_SEP}{_POINT})*"  # (a) and (b)   (c) or (e)   (a) to (d)
_ORDINAL = r"(?:first|second|third|fourth|fifth|sixth)"
_SUBPARAGRAPH = rf"(?:,\s*{_ORDINAL}\s+subparagraph)"  # subparagraphs aren't Units: skipped
_ARTICLE_ITEM = r"(?:\d+(?:\(\d+\))?|\(\d+\))"  # 6   6(2)   (4) as in "22(1) and (4)"
_ROMAN = r"[IVXL]+\b"
_ACT = (
    r"(?:Regulation|Directive|Decision)\s+"
    r"(?:\((?:EU|EC|EEC|EU,\s*Euratom)\)\s+)?(?:No\s+)?\d+/\d+(?:/[A-Z]+)?"
)
# The optional "of <act>" tail that moves a reference into another legal act,
# or a Treaty / Charter tail ("Article 16 TFEU") that we have no IDs for.
_OF_ACT = (
    rf"(?:,?\s+of\s+(?P<act>{_ACT}|th(?:is|at)\s+(?:Regulation|Directive|Decision))"
    r"|(?P<treaty>\s+(?:TFEU|TEU)\b|\s+of\s+the\s+(?:Treaty|Charter|Annex\s+to)\b))?"
)

_ACT_PARTS = re.compile(
    r"(?P<kind>Regulation|Directive|Decision)\s+(?:\([^)]*\)\s+)?(?P<no>No\s+)?(?P<a>\d+)/(?P<b>\d+)"
)
_CELEX_TYPE = {"Regulation": "R", "Directive": "L", "Decision": "D"}
_IN_CORPUS = {"32016R0679": "GDPR", "32024R1689": "AIA"}


@dataclass
class _Context:
    """Where the text sits, parsed from its source Unit ID."""

    regulation: str  # "AIA"
    article: str | None  # "6" when the source is inside Article 6
    paragraph: str | None  # "2" when the source is inside Article 6(2)

    @classmethod
    def from_unit_id(cls, unit_id: str) -> "_Context":
        parts = unit_id.split(".")
        if len(parts) > 1 and parts[1].startswith("Art"):
            # Heuristic: the segment after an Article is its Paragraph. In an
            # Article without numbered paragraphs it is really a Point; any
            # target that doesn't exist is caught later by the build step.
            return cls(parts[0], parts[1][3:], parts[2] if len(parts) > 2 else None)
        return cls(parts[0], None, None)


@dataclass
class _Found:
    start: int
    matched_text: str
    target_id: str | None


# A handler turns one regex match into zero or more target IDs (None = unresolved).
_Handler = Callable[[re.Match[str], _Context], list[str | None]]


def extract_cross_references(text: str, source_id: str) -> list[CrossReference]:
    context = _Context.from_unit_id(source_id)
    used = [False] * len(text)  # which characters a pattern has already claimed
    found: list[_Found] = []

    for pattern, handler in _PATTERNS:
        for match in pattern.finditer(text):
            start, end = match.span()
            if any(used[start:end]):
                continue
            for i in range(start, end):
                used[i] = True
            for target in handler(match, context):
                found.append(_Found(start, match.group(0), target))

    found.sort(key=lambda f: f.start)  # report edges in reading order

    edges: list[CrossReference] = []
    seen: set[str] = set()
    for item in found:
        if item.target_id is not None:
            if item.target_id in seen:
                continue  # the same target named twice in one Unit: one edge
            seen.add(item.target_id)
        edges.append(
            CrossReference(
                source_id=source_id,
                target_id=item.target_id,
                matched_text=item.matched_text,
                resolved=item.target_id is not None,
            )
        )
    return edges


# --- Resolving legal acts --------------------------------------------------------


def act_target(act: str, context: _Context) -> str | None:
    """'Regulation (EU) 2016/679' -> 'GDPR'; other acts -> 'EXT.{CELEX}'.

    'this Regulation' -> the source's own Regulation; 'that Regulation' -> None,
    because "that" points back to an act named earlier, which we can't see.
    """
    if act.startswith("this "):
        return context.regulation
    if act.startswith("that "):
        return None
    celex = _celex(act)
    if celex is None:
        return None
    return _IN_CORPUS.get(celex, f"EXT.{celex}")


def _celex(act: str) -> str | None:
    """Build the CELEX number EUR-Lex uses to identify a legal act.

    CELEX = "3" (legislation) + year + type letter + 4-digit number:
    Regulation (EU) 2019/1020 -> 32019R1020, Directive 95/46/EC -> 31995L0046,
    Regulation (EC) No 765/2008 -> 32008R0765.
    """
    match = _ACT_PARTS.search(act)
    if match is None:
        return None
    first, second = match["a"], match["b"]
    # Most acts are written year/number ("2016/679", "2002/58/EC", "95/46/EC").
    # Older Regulations are number/year: marked by "No" ("No 765/2008"), or
    # recognisable because the first part can't be a year ("2913/92").
    first_is_year = len(first) == 2 or 1950 <= int(first) <= 2099
    if match["no"] or not first_is_year:
        number, year = first, second
    else:
        year, number = first, second
    if len(year) == 2:
        year = ("19" if int(year) >= 50 else "20") + year
    return f"3{year}{_CELEX_TYPE[match['kind']]}{int(number):04d}"


# --- Handlers: one per pattern ---------------------------------------------------


def _with_act(match: re.Match[str], context: _Context) -> tuple[str | None, bool]:
    """Which Regulation the match refers to, and whether it's an external act.

    Returns (prefix, is_external): ("GDPR", False), ("EXT.3...", True), or
    (None, False) when the act can't be identified.
    """
    if match.groupdict().get("treaty"):
        return None, False  # a Treaty or the Charter: outside the corpus, no ID
    act = match.groupdict().get("act")
    if not act:
        return context.regulation, False
    target = act_target(act, context)
    if target is None or target.startswith("EXT."):
        return target, True
    return target, False


def _labels(points: str | None) -> list[str]:
    """'(c) or (e)' -> ['c', 'e'];  '(a) to (d)' -> ['a', 'b', 'c', 'd']."""
    if not points:
        return []
    labels = re.findall(r"\(([a-z]+|\d+)\)", points)
    if re.search(r"\s+to\s+", points) and len(labels) == 2:
        first, last = labels
        if first.isdigit() and last.isdigit():
            return [str(n) for n in range(int(first), int(last) + 1)]
        if len(first) == 1 and len(last) == 1:
            return [chr(c) for c in range(ord(first), ord(last) + 1)]
    return labels


def _numbers(items: str) -> list[str]:
    """'1, 2 and 5' -> ['1', '2', '5'];  '1 to 3' -> ['1', '2', '3']."""
    result: list[str] = []
    for sep, number in re.findall(rf"({_SEP})?(\d+)", items):
        if sep and re.search(r"\bto\b", sep) and result:
            result.extend(str(n) for n in range(int(result[-1]) + 1, int(number) + 1))
        else:
            result.append(number)
    return result


def _join(*segments: str | None) -> str:
    return ".".join(s for s in segments if s)


def _point_of_article(match: re.Match[str], context: _Context) -> list[str | None]:
    """point (c) or (e) of Article 6(1)"""
    prefix, external = _with_act(match, context)
    if prefix is None or external:
        return [prefix]
    article = _join(f"{prefix}.Art{match['art']}", match["par"])
    return [f"{article}.{label}" for label in _labels(match["pts"])]


def _articles(match: re.Match[str], context: _Context) -> list[str | None]:
    """Article 6(2) | Articles 9, 10 and 11 | Articles 91 to 94 | Article 22(1) and (4)
    | Article 5(1), first subparagraph, point (h)"""
    prefix, external = _with_act(match, context)
    if prefix is None or external:
        return [prefix]

    targets: list[str] = []
    article = ""
    for sep, number, paragraph in re.findall(
        rf"({_SEP})?(?:Articles?\s+)?(\d+)?(?:\((\d+)\))?(?=\D|$)", match["items"]
    ):
        if not number and not paragraph:
            continue  # findall also yields empty matches between items
        if not number:  # "(4)" in "Article 22(1) and (4)": same Article
            targets.append(_join(f"{prefix}.Art{article}", paragraph))
            continue
        if sep and re.search(r"\bto\b", sep) and article and not paragraph:
            targets.extend(f"{prefix}.Art{n}" for n in range(int(article) + 1, int(number) + 1))
        else:
            targets.append(_join(f"{prefix}.Art{number}", paragraph))
        article = number

    if match["pts"] and targets:  # ", point (h)" belongs to the last Article named
        last = targets.pop()
        targets.extend(f"{last}.{label}" for label in _labels(match["pts"]))
    return list(targets)


def _point_of_paragraph(match: re.Match[str], context: _Context) -> list[str | None]:
    """point (a) of paragraph 1 | point (f) of the first subparagraph | of this paragraph"""
    if context.article is None:
        return [None]
    paragraph = match["par"] or context.paragraph
    base = _join(f"{context.regulation}.Art{context.article}", paragraph)
    return [f"{base}.{label}" for label in _labels(match["pts"])]


def _paragraphs(match: re.Match[str], context: _Context) -> list[str | None]:
    """paragraph 2 | paragraphs 1 to 7 | paragraph 1, first subparagraph, point (h)"""
    article = match["art"] or context.article
    if article is None:
        return [None]
    targets = [f"{context.regulation}.Art{article}.{n}" for n in _numbers(match["items"])]
    if match["pts"] and targets:
        last = targets.pop()
        targets.extend(f"{last}.{label}" for label in _labels(match["pts"]))
    return list(targets)


def _annexes(match: re.Match[str], context: _Context) -> list[str | None]:
    """Annex III | Annexes VI and VII | point 2 of Annex III | Section A of Annex VIII
    | Annex III, point 1(a)"""
    prefix, external = _with_act(match, context)
    if prefix is None or external:
        return [prefix]
    annexes = [f"{prefix}.Annex{n}" for n in re.findall(r"[IVXL]+", match["items"])]
    if len(annexes) != 1:
        return list(annexes)  # sub-parts only make sense with a single Annex
    annex = annexes[0]
    section = match["sec"] or match["sec2"]
    if section:
        return [f"{annex}.Sec{section}"]
    points = match["pitems"] or match["pt2"]
    if not points:
        return [annex]
    return [
        _join(annex, number, letter)
        for number, letter in re.findall(r"(\d+)(?:\s*\(([a-z]+)\))?", points)
    ]


def _chapters(match: re.Match[str], context: _Context) -> list[str | None]:
    """Chapter III | Chapter III, Section 2 | Chapter V, Sections 2 and 3"""
    prefix, external = _with_act(match, context)
    if prefix is None or external:
        return [prefix]
    chapter = f"{prefix}.Ch{match['ch']}"
    if not match["secs"]:
        return [chapter]
    return [f"{chapter}.Sec{n}" for n in _numbers(match["secs"])]


def _this_article(match: re.Match[str], context: _Context) -> list[str | None]:
    if context.article is None:
        return [None]
    article = f"{context.regulation}.Art{context.article}"
    if match.group(0).endswith("paragraph"):
        return [_join(article, context.paragraph)] if context.paragraph else [None]
    return [article]


def _bare_points(match: re.Match[str], context: _Context) -> list[str | None]:
    """point (a): a Point of the paragraph the text is in."""
    if context.article is None:
        return [None]
    base = _join(f"{context.regulation}.Art{context.article}", context.paragraph)
    return [f"{base}.{label}" for label in _labels(match["pts"])]


def _act(match: re.Match[str], context: _Context) -> list[str | None]:
    """Regulation (EU) 2016/679 | Directive 95/46/EC (a whole legal act)"""
    return [act_target(match.group(0), context)]


# --- The patterns, most specific first -------------------------------------------

_PATTERNS: list[tuple[re.Pattern[str], _Handler]] = [
    (
        re.compile(
            rf"[Pp]oints?\s+(?P<pts>{_POINTS})\s+of\s+Article\s+(?P<art>\d+)"
            rf"(?:\((?P<par>\d+)\))?{_SUBPARAGRAPH}?{_OF_ACT}"
        ),
        _point_of_article,
    ),
    (
        re.compile(
            # "Article 6(4) and Article 9(2)": the word "Article" may repeat in a list.
            rf"Articles?\s+(?P<items>{_ARTICLE_ITEM}(?:{_SEP}(?:Articles?\s+)?{_ARTICLE_ITEM})*)"
            rf"{_SUBPARAGRAPH}?(?:,\s*points?\s+(?P<pts>{_POINTS}))?{_OF_ACT}"
        ),
        _articles,
    ),
    (
        re.compile(
            rf"[Pp]oints?\s+(?P<pts>{_POINTS})\s+of\s+"
            rf"(?:paragraph\s+(?P<par>\d+)|this\s+paragraph|the\s+{_ORDINAL}\s+subparagraph)"
            r"(?:\s+of\s+this\s+Article)?"
        ),
        _point_of_paragraph,
    ),
    (
        re.compile(
            rf"[Pp]aragraphs?\s+(?P<items>\d+(?:{_SEP}\d+)*){_SUBPARAGRAPH}?"
            rf"(?:,\s*points?\s+(?P<pts>{_POINTS}))?"
            r"(?:\s+of\s+(?:this\s+Article|Article\s+(?P<art>\d+)))?"
        ),
        _paragraphs,
    ),
    (
        re.compile(
            r"(?:[Pp]oints?\s+(?P<pitems>\d+(?:\s*\([a-z]+\))?"
            rf"(?:{_SEP}\d+(?:\s*\([a-z]+\))?)*),?\s+of\s+"
            r"|[Ss]ection\s+(?P<sec>[A-Z0-9])\s+of\s+)?"
            rf"Annex(?:es)?\s+(?P<items>{_ROMAN}(?:{_SEP}{_ROMAN})*)"
            r"(?:,\s*(?:[Pp]oint\s+(?P<pt2>\d+(?:\s*\([a-z]+\))?)|[Ss]ection\s+(?P<sec2>[A-Z0-9])\b))?"
            rf"{_OF_ACT}"
        ),
        _annexes,
    ),
    (
        re.compile(
            rf"Chapter\s+(?P<ch>{_ROMAN})(?:,\s*Sections?\s+(?P<secs>\d+(?:{_SEP}\d+)*))?{_OF_ACT}"
        ),
        _chapters,
    ),
    (re.compile(r"\bthis\s+(?:Article|paragraph)"), _this_article),
    (re.compile(rf"[Pp]oints?\s+(?P<pts>{_POINTS})"), _bare_points),
    (re.compile(_ACT), _act),
]
