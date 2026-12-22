# Phase 2: Evaluation, explained

Phase 2 builds the **exam** and the **grader** before any real pipeline exists. The exam is the **Gold set**: 50 questions with reference answers and the Units a correct answer must cite. The harness marks the exam: it puts every question to a pipeline and scores each answer. Classic, Graph and Agentic RAG (Phases 3 to 5) all take this same exam, so their scores can be compared.

The words in bold are defined in [`GLOSSARY.md`](../../GLOSSARY.md) under "Evaluation". Two decisions have their own records: [ADR 0002](../adr/0002-citation-scoring.md) (why there are two citation scores) and [ADR 0003](../adr/0003-llm-generated-gold-set.md) (why an LLM writes the questions). Read those first.

---

## 1. The big picture

```
ragulation eval generate                 ragulation eval run --pipeline oracle
  (Opus, once)                             (once per Run)

  data/processed/ ──► pick seed Units ──►  evals/gold/gold.json ──► pipeline.answer()  one at a time
                      draft (Opus)                                  │
                      check ×4                                      ▼
                  ──► evals/gold/gold.json                        score citations (pure code)
                                                                    Judge (Haiku)  10 at once
                                                                    │
                                                                    ▼
                                                      evals/results/oracle/<time>.json + .md
```

Try it (needs Anthropic credentials: `ant auth login`, or set `ANTHROPIC_API_KEY` in `.env`):

```bash
uv run ragulation eval generate              # ~50 questions, ~2-3 Opus calls each
uv run ragulation eval run --pipeline abstain           # no LLM calls at all
uv run ragulation eval run --pipeline oracle --limit 5  # a cheap first try of the Judge
```

---

## 2. The files

| File | What it does | Node analogy |
|---|---|---|
| `eval/gold.py` | The Gold set's file format, fingerprints, load/save, the Corpus check | zod schemas + a small repository |
| `eval/generate.py` | Picks seeds, drafts questions with Opus, runs the four checks | a script with a worker pool |
| `eval/scoring.py` | Strict and Article-level citation scores | pure utility functions |
| `eval/judge.py` | The LLM Judge: correctness and Faithfulness | a service wrapping an API |
| `eval/runner.py` | Runs one pipeline over the Gold set, scores everything, sums it up | the test runner |
| `eval/results.py` | The results file format, Markdown table | a report formatter |
| `eval/pipelines.py` | The `oracle` and `abstain` test pipelines, and the name → pipeline registry | a plugin map |
| `llm.py` | Now also: price table, `track_usage()`, the usage callback | middleware that counts tokens |
| `cli.py` | `ragulation eval generate` / `run` | commander.js sub-commands |

---

## 3. Following one question through

**Generate.** The script picks `AIA.Art5.1.f` (emotion recognition at work) as a Lookup seed. Opus gets its text, with every Unit ID in `[brackets]`, and writes:

```json
{
  "id": "lookup-004",
  "category": "lookup",
  "question": "Can an employer use AI to infer how employees feel?",
  "reference_answer": "No, unless it is for medical or safety reasons.",
  "expected_units": [{"unit_id": "AIA.Art5.1.f", "fingerprint": "a91c…"}],
  "seed_units": [{"unit_id": "AIA.Art5.1.f", "fingerprint": "a91c…"}],
  "version": 1, "origin": "llm", "reviewed": false
}
```

The four checks: `AIA.Art5.1.f` exists, it covers the seed, the question isn't a near-copy of another, and a second Opus call agrees the seed text supports the answer.

**Run.** A pipeline answers "No, it's banned." and cites `AIA.Art5`. The harness scores it:

| Score | Why | Value |
|---|---|---|
| Strict precision / recall | `AIA.Art5` is *broader* than `AIA.Art5.1.f`: not a Citation hit | 0 / 0 |
| Article-level precision / recall | both round up to `AIA.Art5` | 1 / 1 |
| Correctness (Judge) | right conclusion, missing the exception | 0.5 |
| Faithfulness (Judge) | "it's banned" is in the text of `AIA.Art5` | 1.0 |
| Latency, tokens, cost | measured by the harness, not the pipeline | e.g. 2.1 s, $0.003 |

For an **Unanswerable** question only one thing counts: did the pipeline set `abstained=True`?

---

## 4. `gold.py`: fingerprints

```python
def fingerprint(unit_id, units):
    text = normalize_text(full_text(unit_id, units))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
```

- It hashes the **full** text (the Unit and all its children), so a change to a Point also changes its Paragraph's fingerprint.
- `normalize_text` collapses whitespace and turns curly quotes into straight ones, so a cosmetic parser fix doesn't look like a real change.
- Nothing reads fingerprints yet. They're saved now so that [#16](https://github.com/vahidvdn/RAGulation/issues/16) can later repair the Gold set after a Corpus change, without changing the file format. It's like adding a `createdAt` column on day one.

`eval generate` refuses to overwrite an existing `gold.json` unless you pass `--force`: a new Gold set is a new exam, and old scores stop being comparable. `eval run` refuses a Gold set whose `corpus_hashes` don't match `data/processed/manifest.json`.

Python ideas you'll meet:

- **`str.maketrans` / `str.translate`** replace characters by a lookup table, like a chain of `.replaceAll()` calls in one pass.
- **`@property`** makes a method readable like a field: `question.expected_ids`, no `()`. It's a JS getter.

---

## 5. `generate.py`: a worker pool

Drafting is slow (each call takes seconds), so up to 10 run at once:

```python
with ThreadPoolExecutor(max_workers=10) as pool:
    results = pool.map(lambda seed: _try(seed, corpus, drafter), batch)
```

- `ThreadPoolExecutor(max_workers=10)` is `p-limit(10)`: a pool of 10 workers that take items one by one.
- `pool.map(f, items)` is `Promise.all(items.map(f))` with that limit, and it returns results **in input order**.
- Threads are fine here because the work is waiting on the network. Python's GIL only gets in the way of CPU-heavy threads.

The near-duplicate check runs in the main thread, after results come back, because it needs the list of questions accepted so far (in every category).

`pool.submit(f, ...)` starts one task and returns a `Future`, which is Python's `Promise`; `future.result()` waits for it like `await`.

Seeds are shuffled with `random.Random(seed)`, so the same `--seed` picks the same seed Units. The LLM's wording still differs from run to run.

Multi-hop and Cross-regulation seeds come from `edges.json`. A Multi-hop seed is one Cross-reference between two different Articles: two hops of text, which is the smallest "chain". There are only about 18 usable AIA → GDPR edges, so the generator fails clearly ("cross-regulation: only 7 of 10 questions passed the checks") rather than looping forever if too many drafts are rejected.

---

## 6. `scoring.py`: the two scores

```python
def is_within(cited, expected):
    return cited == expected or cited.startswith(expected + ".")
```

The trailing dot matters: `AIA.Art50` must not count as inside `AIA.Art5`. Article level just keeps the first two ID segments: `AIA.Art5.1.f` → `AIA.Art5`.

`SCORING_VERSION` is written into every results file. If a rule here ever changes, bump it, so nobody compares Runs scored under different rules.

---

## 7. `llm.py`: counting tokens without touching pipelines

Pipelines don't report their own cost. Instead every model made by `get_chat_model()` carries a `UsageCallback`, and the harness wraps each question in `track_usage()`:

```python
with track_usage() as usage:
    answer = pipeline.answer(question)
usage.input_tokens, usage.cost_usd
```

- `track_usage` stores the tracker in a **`ContextVar`**, Python's version of Node's `AsyncLocalStorage`: each thread sees its own value. That's how 10 Judge threads each count their own tokens.
- `@contextmanager` turns a generator into a `with` block: code before `yield` runs on entry, code in `finally` on exit.
- The callback records tokens per model; `UsageTracker.cost_usd` prices them with `PRICES_PER_MILLION`. A model missing from the table costs 0, so add new models there.
- Thread pools don't inherit a `ContextVar`. The generator therefore submits each task with `copy_context().run(...)`, so drafting threads still report to the caller's tracker. A Phase 3 pipeline that uses its own threads must do the same, or use LangChain's `.batch()`, which already does.

The harness also times each `answer()` call itself and overwrites the pipeline's `answer.usage` (tokens, cost and latency) with what it measured. A pipeline can't under-report its own time.

---

## 8. `judge.py`: structured output

```python
model.with_structured_output(CorrectnessVerdict, method="json_schema")
```

The model must reply with JSON matching the Pydantic model, which is then validated, like `schema.parse(JSON.parse(reply))` in zod. `method="json_schema"` uses the API's structured outputs. The default method forces a tool call, which current Claude models reject.

- **Correctness**: `"wrong" | "partial" | "correct"` → 0 / 0.5 / 1, plus a one-line reason. Three coarse levels are more consistent from a small model than a 1–10 scale.
- **Faithfulness**: the Judge lists the answer's claims and marks each one supported or not by the cited Units' text. Score = supported ÷ total. An answer with no citations scores 0 without asking the Judge.
- `Judge` is a `Protocol`, a structural interface like a TS `interface`. The tests pass a `FakeJudge` with the same two methods.
- `LLMJudge` builds its model on first use (`@cached_property`), so `eval run --pipeline abstain` never calls the API.

---

## 9. `runner.py`: one at a time, then 10 at once

1. **Answer phase**, sequential. Latency is a score; parallel calls would add rate-limit waiting to it, hurting Agentic RAG (many calls per question) most.
2. **Judge phase**, 10 at once. The Judge's time isn't scored.

Rules worth knowing:

- An exception in `pipeline.answer()` doesn't stop the Run. The row gets the error message and zeros, and the summary counts errors. A Judge failure is handled the same way: what couldn't be graded counts as 0.
- Abstaining on an answerable question scores 0 on everything.
- Unanswerable questions skip citation and Judge scores; they feed the **correct-abstention rate** (higher is better). Abstaining elsewhere feeds the **false-abstention rate** (lower is better).
- The Judge's cost is reported separately and never counted against the pipeline.

`run_pipeline(..., *, limit=None, ...)`: the bare `*` means every argument after it must be passed by name (`limit=5`), like an options object in TS.

---

## 10. Tests

| Test file | Seam | What it catches |
|---|---|---|
| `tests/eval/test_scoring.py` | `score_citations()`, as a table | more-precise / broader citations, `Art5` vs `Art50`, Recital/Annex rounding |
| `tests/eval/test_fingerprint.py` | `fingerprint()` | whitespace/quote changes must not matter; a child's change must |
| `tests/eval/test_generate.py` | `generate_gold()` with a fake drafter, and the checks | target mix, fixed seed, clear failure, each structural check |
| `tests/eval/test_runner.py` | `run_pipeline()` with `oracle`, `abstain` and a fake Judge | full marks, abstention rates, error rows, harness-measured latency, `limit` |
| `tests/eval/test_cli_eval.py` | the CLI | the `--force` guard, the Corpus check, a full `abstain` Run writing JSON + Markdown |
| `tests/test_llm_usage.py` | `track_usage()` with LangChain's fake chat model | per-model token sums and prices |
| `tests/eval/test_judge_integration.py` | `oracle` with the real Judge | marked `integration`; run with `uv run pytest -m integration` |

New pytest idioms:

- **`conftest.py`** holds fixtures shared by every test in its folder; pytest loads it automatically. `tests/eval/conftest.py` provides a tiny Corpus, a tiny Gold set and the fake Judge.
- **`monkeypatch.setenv`** sets an environment variable for one test and undoes it afterwards. `get_settings.cache_clear()` is needed because settings are cached with `@lru_cache`.
- A **fake clock** (`clock=lambda: next(ticks)`) makes latency tests exact instead of depending on the real time.

---

## 11. Known limits

- The Gold set has no human review yet (`reviewed: false`). With 10–15 questions per category, only large score gaps between pipelines mean anything.
- The keyword search behind the Unanswerable check is crude word overlap. It's good enough to catch an obviously answerable question, not a subtle one.
- `is_within` works on ID text, so an Article never counts as "inside" its Chapter. Expected Units are never Chapters, so this doesn't matter today.
- Repairing the Gold set after a Corpus change is [#16](https://github.com/vahidvdn/RAGulation/issues/16), scheduled for Phase 3.
