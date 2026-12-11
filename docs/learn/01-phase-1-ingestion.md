# Phase 1: Ingestion, explained

Phase 1 turns the AI Act and the GDPR into a structured **Corpus**: every Article, Paragraph, Point, Recital and Annex becomes a **Unit** with a stable **Unit ID**, plus a list of **Cross-references** between them. Classic, Graph and Agentic RAG all read from this one Corpus.

The words in bold are defined in [`GLOSSARY.md`](../../GLOSSARY.md). The Unit ID rules and why they look the way they do are in [ADR 0001](../adr/0001-unit-id-grammar.md). Read those two first.

---

## 1. The big picture

```
ragulation ingest fetch          ragulation ingest build
  (network)                        (offline)

  CELLAR ──► data/raw/aia.html  ──► parse.py ──► Units ──► data/processed/aia.json
         ──► data/raw/gdpr.html               ──► crossrefs.py ──► data/processed/edges.json
         ──► data/processed/manifest.json (URL, date, sha256 of each download)
```

- **fetch** downloads the two regulations and writes the Manifest. It's the only step that needs the network.
- **build** checks the downloads against the Manifest's hashes, parses them, finds the Cross-references, and writes the JSON. You can run it as often as you like.
- `data/processed/` is **committed to git**, so the evals and every pipeline use exactly the same text. `data/raw/` is ignored: anyone can download it again with `fetch`.

Try it:

```bash
uv run ragulation ingest fetch
uv run ragulation ingest build      # "2565 units, 1924 edges (1844 resolved)"
```

The Makefile wraps these as `make fetch` and `make corpus`, like `npm run` scripts in `package.json`. The `make` targets are shortcuts; the CLI is the real interface, and it is what you call when you need options or run it from another tool.

---

## 2. The files

| File | What it does | Node analogy |
|---|---|---|
| `ingest/models.py` | The data shapes: `Unit`, `CrossReference`, `Manifest`, and the `UnitId` type | zod schemas + their inferred types |
| `ingest/parse.py` | HTML page → list of Units | a `cheerio` scraper |
| `ingest/crossrefs.py` | Text → Cross-references, with regex | a hand-written tokenizer |
| `ingest/corpus.py` | Runs the build, saves and loads the JSON, `full_text()` | the "service" that ties it together |
| `ingest/fetch.py` | Downloads the HTML and writes the Manifest | a `fetch()` script |
| `cli.py` | Adds `ragulation ingest fetch` / `build` | commander.js sub-commands |

---

## 3. `models.py`: Pydantic models and a validated string type

```python
# ingest/models.py
UnitId = Annotated[str, StringConstraints(pattern=UNIT_ID_PATTERN)]

# pipelines/base.py (Phase 0's Citation, now using the new type)
class Citation(BaseModel):
    unit_id: UnitId
```

- `Annotated[str, ...]` is still a `str`, with a validation rule attached. In zod terms it's `z.string().regex(UNIT_ID_PATTERN)`. Pydantic checks it whenever a model is created, so `Citation(unit_id="Art 6")` raises a `ValidationError`. That's why a pipeline can no longer cite a malformed ID.
- `Literal["AIA", "GDPR"]` is a TS string-literal union: `"AIA" | "GDPR"`.
- `Field(default_factory=list)` gives every Unit its own fresh `children` list.
- Saving and loading: `model.model_dump_json(indent=2)` is `JSON.stringify(obj, null, 2)`, and `Model.model_validate_json(text)` is `schema.parse(JSON.parse(text))`. It validates on the way in.

A Unit stores only its **own** text. The text of its Points lives on the Points. When you need the whole Article as one string, `full_text("AIA.Art5", corpus.units)` stitches the subtree back together.

---

## 4. `parse.py`: reading the HTML

EUR-Lex marks up both regulations the same way. The parser relies on these ids:

| Unit | HTML |
|---|---|
| Recital | `<div id="rct_27">` holding a table: `(27)` &#124; text |
| Chapter / Section | `<div id="cpt_III">`, `<div id="cpt_III.sct_2">` |
| Article | `<div id="art_6">`, heading in `<div class="eli-title">` |
| Paragraph | `<div id="006.002">`, text starts with `2.` |
| Point | **no id**: a 2-cell `<table>`, `(a)` &#124; text. A sub-point is a table nested in the text cell |
| Annex | `<div id="anx_III">`, mostly flat `<p>` and `<table>` siblings |

BeautifulSoup works like `cheerio`: `soup.find(id="enc_1")` is `$("#enc_1")`, and `tag.get_text()` is `.text()`.

Python ideas you'll meet:

- **The walrus operator `:=`** assigns and tests in one go:
  ```python
  if match := _ARTICLE_ID.match(element_id):
      ...  # use match here
  ```
  It's the same as `const match = re.exec(...); if (match) { ... }`.
- **`match[1]`** reads regex group 1, like `match[1]` in JS.
- **Recursion over a tree.** `_parse_block` reads text into the current Unit and calls `_add_point` for each table, which calls `_parse_block` again on the table's text cell. That's how sub-points nest.
- **A leading underscore** (`_Tree`, `_parse_block`) means "private to this module". It's a naming convention, not enforced, like a function you don't `export`.

Edge cases the parser handles (all from ADR 0001):

- **No numbered paragraphs.** GDPR Art. 4 has none, so its Points hang directly off the Article: `GDPR.Art4.1`.
- **Subparagraphs** (plain paragraphs after a list) stay as text in their Paragraph.
- **Definitions.** Top-level Points of AIA Art. 3 and GDPR Art. 4 get `kind="definition"` and a `term`.
- **Annexes** are walked in order with a tiny state machine. A heading like `Section A — ...` opens a Section, and `3. Quality management system` opens a Point. Content after it belongs to that Section or Point.
- **Repeated labels.** AIA Art. 43(1) has a second `(a)`, `(b)` list. Since IDs must be unique, the second list stays as text in the Paragraph instead of being lost.

---

## 5. `crossrefs.py`: finding references with regex

`extract_cross_references("referred to in paragraph 1 and Annex III", "AIA.Art6.2")` returns two edges, to `AIA.Art6.1` and `AIA.AnnexIII`.

How it works:

1. **Patterns are tried most-specific first.** "Article 9(1) of Regulation (EU) 2016/679" must become one edge to `GDPR.Art9.1`, not that edge plus a second one to the whole GDPR. Once a pattern matches, those characters are marked as used and nothing else can match inside them.
2. **Relative phrases are resolved against the source Unit.** "paragraph 1" inside `AIA.Art6.2` becomes `AIA.Art6.1`, and "this Article" becomes `AIA.Art6`.
3. **Lists and ranges expand.** "Articles 91 to 94" gives four edges.
4. **Legal acts.** "Regulation (EU) 2016/679" is the GDPR, which is in the Corpus. Other acts become `EXT.{CELEX}` placeholders. CELEX is EUR-Lex's ID scheme: `3` + year + type letter + 4-digit number, so Directive 95/46/EC becomes `EXT.31995L0046`.
5. **Unresolvable references are kept** with `target_id=None, resolved=False`. Examples are "of that Regulation", where "that" points back to an act named earlier, and Treaty or Charter articles ("Article 16 TFEU").

Regex tips used here:

- `r"..."` is a raw string, so backslashes stay as written. Always use it for regexes.
- `(?P<name>...)` is a named group, read as `match["name"]`. JS uses `(?<name>...)`.
- `(?:...)` groups without capturing, the same as in JS.
- Patterns are built from smaller f-strings (`_SEP`, `_POINTS`, ...) so each piece stays readable.

The extractor only sees text, so it can't know whether a target exists. The build step (`_check_targets` in `corpus.py`) marks edges to nonexistent Units as unresolved. One example is "paragraph 3" in Articles 102–110, which amend *other* acts.

---

## 6. `fetch.py`: why CELLAR and not eur-lex.europa.eu

The eur-lex.europa.eu website puts a JavaScript bot check in front of scripted downloads, and a script can't pass it. CELLAR, the Publications Office's repository behind EUR-Lex, serves **the identical XHTML** at `https://publications.europa.eu/resource/celex/{CELEX}`. We checked that both copies parse to the same Units. The `Accept` and `Accept-Language` headers tell CELLAR which format and language to return.

`with httpx.Client(...) as client:` is a **context manager**. The client is closed when the block ends, even if an error is raised, like `try { ... } finally { client.close() }`.

---

## 7. Tests

There are four test files, one per public interface ("seam"):

| Test file | Seam | What it catches |
|---|---|---|
| `tests/ingest/test_unit_id.py` | `Citation` / `UnitId` | IDs that break the grammar |
| `tests/ingest/test_parse.py` | `parse_regulation()` on real HTML snippets in `tests/fixtures/` | wrong tree, IDs, definitions, annexes |
| `tests/ingest/test_crossrefs.py` | `extract_cross_references()`, as a table of real phrasings | regex, range and resolution bugs |
| `tests/ingest/test_corpus.py` | the committed `data/processed/` | quirks of the full pages: counts (113/180/13/99/173), unique IDs, edge integrity |

New pytest idioms:

- **`@pytest.mark.parametrize`** runs one test once per row of a table, like Jest's `test.each`.
- **`@pytest.fixture(scope="module")`** builds an input once per file and injects it into any test that names it as a parameter. It's a cached `beforeAll`.
- `[edge] = extract_cross_references(...)` **unpacks** a list that must have exactly one item, and fails loudly otherwise.

---

## 8. Known limits

- About 4% of edges are unresolved. Most are "of that Regulation", Treaty articles, or references inside the articles that amend other acts.
- "this Chapter" and "this Section" aren't resolved yet: the extractor sees only the text and the source ID, not the tree.
- Bare "point (a)" is resolved against the source's own Paragraph. If that Point doesn't exist, the build marks the edge unresolved.
