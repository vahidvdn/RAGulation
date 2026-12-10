"""Turn one EUR-Lex HTML page into a flat list of Units (a tree via parent/children).

How EUR-Lex marks up a regulation (checked against both live pages):

- Recitals:   <div id="rct_27"> holding a 2-cell table: "(27)" | text
- Enacting terms live under <div id="enc_1">:
    Chapter   <div id="cpt_III">          heading in <div class="eli-title">
    Section   <div id="cpt_III.sct_2">    heading in <div class="eli-title">
    Article   <div id="art_6">            heading in <div class="eli-title">
    Paragraph <div id="006.002">          text starts with "2.   "
- Annexes:    <div id="anx_III">, mostly flat <p> and <table> elements.
- Points have no id at all. Each Point is a 2-cell <table>: "(a)" | text, and a
  sub-point is a table nested inside its parent's text cell.

The approach is BeautifulSoup (think `cheerio` in Node): load the HTML into a
tree of `Tag` objects, find elements by id or class, read their text.
"""

import re
import warnings
from collections.abc import Iterable

from bs4 import BeautifulSoup, Tag, XMLParsedAsHTMLWarning

from ragulation.ingest.models import Regulation, Unit, UnitKind

# EUR-Lex serves XHTML. Parsing it as HTML works fine; this silences bs4's notice.
warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

_TITLES: dict[Regulation, str] = {
    "AIA": "Artificial Intelligence Act (Regulation (EU) 2024/1689)",
    "GDPR": "General Data Protection Regulation (Regulation (EU) 2016/679)",
}
# Articles whose top-level Points are Definitions.
_DEFINITION_ARTICLES: dict[Regulation, str] = {"AIA": "3", "GDPR": "4"}

_CHAPTER_ID = re.compile(r"^cpt_([IVXLC]+)$")
_SECTION_ID = re.compile(r"^cpt_([IVXLC]+)\.sct_(\d+)$")
_ARTICLE_ID = re.compile(r"^art_(\d+)$")
_PARAGRAPH_ID = re.compile(r"^\d{3}\.(\d{3})$")
_RECITAL_ID = re.compile(r"^rct_(\d+)$")
_ANNEX_ID = re.compile(r"^anx_([IVXLC]+)$")

_PARAGRAPH_NUMBER = re.compile(r"^\d+\.\s+")  # the "2.   " that starts a paragraph
_DEFINED_TERM = re.compile("^\u2018([^\u2019]+)\u2019")  # the term in curly quotes
_ANNEX_SECTION = re.compile(r"^Section\s+([A-Z0-9]+)\b[\s.\u2014-]*(.*)$")  # "Section A - ..."
_ANNEX_NUMBERED_HEADING = re.compile(r"^(\d+)\.\s+(.*)$")  # "3.   Quality management system"


def parse_regulation(html: str, regulation: Regulation) -> list[Unit]:
    """Parse a full EUR-Lex page (or an excerpt of one) into Units, in document order."""
    soup = BeautifulSoup(html, "lxml")
    tree = _Tree(regulation)
    root = tree.add(regulation, "regulation", parent=None, heading=_TITLES[regulation])
    # `add` returns `Unit | None`; the first Unit can never clash. The assert
    # tells mypy (and the reader) that `root` is a Unit from here on.
    assert root is not None

    for div in soup.find_all("div", id=_RECITAL_ID):
        _parse_recital(tree, div, root)

    enacting_terms = soup.find(id="enc_1")
    if isinstance(enacting_terms, Tag):
        _parse_division(tree, enacting_terms, root)

    for div in soup.find_all("div", id=_ANNEX_ID):
        _parse_annex(tree, div, root)

    return tree.units


class _Tree:
    """Collects Units and wires up parent/children links as they are added.

    The leading underscore marks it as private to this module (a convention,
    not enforced, like a non-exported TS class).
    """

    def __init__(self, regulation: Regulation) -> None:
        self.regulation = regulation
        self.units: list[Unit] = []
        self._by_id: dict[str, Unit] = {}

    def add(
        self,
        unit_id: str,
        kind: UnitKind,
        parent: Unit | None,
        label: str | None = None,
        heading: str | None = None,
    ) -> Unit | None:
        """Add a Unit. Returns None (adds nothing) if the ID is already taken."""
        if unit_id in self._by_id:
            return None
        unit = Unit(
            id=unit_id,
            regulation=self.regulation,
            kind=kind,
            label=label,
            heading=heading,
            parent_id=parent.id if parent else None,
            binding=kind != "recital",
        )
        self.units.append(unit)
        self._by_id[unit_id] = unit
        if parent:
            parent.children.append(unit_id)
        return unit


# --- Enacting terms: Chapters, Sections, Articles, Paragraphs -----------------


def _parse_division(tree: _Tree, container: Tag, parent: Unit) -> None:
    """Walk a Chapter/Section container, adding the Chapters, Sections, Articles in it."""
    for child in _child_tags(container):
        element_id = str(child.get("id", ""))
        if match := _CHAPTER_ID.match(element_id):
            # `:=` (the "walrus" operator) assigns and tests in one go:
            # like `const match = ...; if (match) {...}`.
            unit = tree.add(
                f"{tree.regulation}.Ch{match[1]}",
                "chapter",
                parent,
                label=match[1],
                heading=_heading(child),
            )
            if unit:
                _parse_division(tree, child, unit)
        elif match := _SECTION_ID.match(element_id):
            unit = tree.add(
                f"{tree.regulation}.Ch{match[1]}.Sec{match[2]}",
                "section",
                parent,
                label=match[2],
                heading=_heading(child),
            )
            if unit:
                _parse_division(tree, child, unit)
        elif match := _ARTICLE_ID.match(element_id):
            _parse_article(tree, child, parent, number=match[1])


def _parse_article(tree: _Tree, div: Tag, parent: Unit, number: str) -> None:
    article = tree.add(
        f"{tree.regulation}.Art{number}", "article", parent, label=number, heading=_heading(div)
    )
    if article is None:
        return
    for child in _child_tags(div):
        if _has_class(child, "oj-ti-art") or _has_class(child, "eli-title"):
            continue  # "Article 6" and the heading: already captured
        if match := _PARAGRAPH_ID.match(str(child.get("id", ""))):
            label = str(int(match[1]))  # "002" -> "2"
            paragraph = tree.add(f"{article.id}.{label}", "paragraph", article, label=label)
            if paragraph:
                _parse_block(tree, _child_tags(child), paragraph)
                paragraph.text = _PARAGRAPH_NUMBER.sub("", paragraph.text, count=1)
        else:
            # An Article with no numbered paragraphs: its text and Points hang
            # directly off the Article (ADR 0001).
            _parse_block(tree, [child], article)


# --- Text and Points (shared by Articles, Paragraphs and Annexes) ------------


def _parse_block(tree: _Tree, elements: Iterable[Tag], owner: Unit) -> None:
    """Read a run of <p>, <table> and <div> elements into `owner`.

    Plain paragraphs become `owner`'s own text; each Point table becomes a child Unit.
    """
    for element in elements:
        if element.name == "table":
            _parse_point_table(tree, element, owner)
        elif element.name == "div" and _has_class(element, "oj-enumeration-spacing"):
            # Annex VI style: <div><p>1.</p><p>text</p></div> instead of a table.
            paragraphs = element.find_all("p", recursive=False)
            if paragraphs:
                _add_point(tree, owner, _text(paragraphs[0]), paragraphs[1:])
        elif element.name == "div":
            _parse_block(tree, _child_tags(element), owner)
        else:  # <p>, and the odd bare <span>
            _append_text(owner, _text(element))


def _parse_point_table(tree: _Tree, table: Tag, owner: Unit) -> None:
    row = table.find("tr")
    cells = row.find_all("td", recursive=False) if isinstance(row, Tag) else []
    # Some tables indent with an extra empty first cell: "" | "3.1." | text.
    while len(cells) > 2 and not _text(cells[0]):
        cells = cells[1:]
    if len(cells) != 2:
        _append_text(owner, _text(table))
        return
    _add_point(tree, owner, _text(cells[0]), _child_tags(cells[1]))


def _add_point(tree: _Tree, owner: Unit, raw_label: str, body: Iterable[Tag]) -> None:
    label = _point_label(raw_label)
    point = tree.add(f"{owner.id}.{label}", "point", owner, label=label) if label else None
    if point is None:
        # No usable label (e.g. a "—" bullet) or a repeated one: keep the words
        # as the owner's text rather than losing them.
        _parse_block(tree, body, owner)
        return
    _parse_block(tree, body, point)
    if owner.kind == "article" and owner.label == _DEFINITION_ARTICLES.get(tree.regulation):
        point.kind = "definition"
        if match := _DEFINED_TERM.match(point.text):
            point.term = match[1]


def _point_label(raw: str) -> str | None:
    """'(a)' -> 'a', '(1)' -> '1', '1.' -> '1', '3.1.' -> '1', '—' -> None."""
    label = raw.strip().strip("()").rstrip(".").split(".")[-1].lower()
    return label if re.fullmatch(r"[0-9]+|[a-z]+", label) else None


# --- Recitals and Annexes ------------------------------------------------------


def _parse_recital(tree: _Tree, div: Tag, root: Unit) -> None:
    number = str(div["id"]).removeprefix("rct_")
    recital = tree.add(f"{tree.regulation}.Rec{number}", "recital", root, label=number)
    cells = div.find_all("td")
    if recital and len(cells) >= 2:
        recital.text = _text(cells[1])


def _parse_annex(tree: _Tree, div: Tag, root: Unit) -> None:
    number = str(div["id"]).removeprefix("anx_")
    titles = div.find_all("p", class_="oj-doc-ti", recursive=False)
    heading = _text(titles[1]) if len(titles) > 1 else None
    annex = tree.add(
        f"{tree.regulation}.Annex{number}", "annex", root, label=number, heading=heading
    )
    if annex is None:
        return

    # Annexes are flat: headings and content are siblings. So we walk them in
    # order and remember which Unit the next piece of content belongs to.
    section = annex  # the Annex itself, or the current "Section A"
    current = annex  # where plain content goes right now
    for child in _child_tags(div):
        if _has_class(child, "oj-doc-ti"):
            continue  # "ANNEX III" and its title: already captured
        if not _has_class(child, "oj-ti-grseq-1"):
            _parse_block(tree, [child], current)
            continue
        heading_text = _text(child)
        if match := _ANNEX_SECTION.match(heading_text):
            new_section = tree.add(
                f"{annex.id}.Sec{match[1]}",
                "section",
                annex,
                label=match[1],
                heading=match[2] or None,
            )
            if new_section:
                section = current = new_section
        elif match := _ANNEX_NUMBERED_HEADING.match(heading_text):
            point = tree.add(
                f"{section.id}.{match[1]}", "point", section, label=match[1], heading=match[2]
            )
            if point:
                current = point
        elif current.kind == "section" and current.heading is None:
            current.heading = heading_text  # "Section 1" then its title on the next line
        else:
            _append_text(current, heading_text)


# --- Small helpers -------------------------------------------------------------


def _child_tags(element: Tag) -> list[Tag]:
    """Direct child elements, skipping bare text and whitespace between tags."""
    return [child for child in element.children if isinstance(child, Tag)]


def _has_class(element: Tag, name: str) -> bool:
    return name in (element.get("class") or [])


def _heading(element: Tag) -> str | None:
    title = element.find("div", class_="eli-title", recursive=False)
    return _text(title) if isinstance(title, Tag) else None


def _text(element: Tag) -> str:
    """Visible text with non-breaking spaces and runs of whitespace collapsed."""
    return re.sub(r"\s+", " ", element.get_text(" ")).strip()


def _append_text(unit: Unit, text: str) -> None:
    if text:
        unit.text = f"{unit.text}\n{text}" if unit.text else text
