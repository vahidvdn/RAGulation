# Phase 2: Evaluation, explained

Phase 2 builds the **exam** and the **grader** before any real pipeline exists. The exam is the **Gold set**: 50 questions with reference answers and the Units a correct answer must cite. The harness marks the exam: it puts every question to a pipeline and scores each answer. Classic, Graph and Agentic RAG (Phases 3 to 5) all take this same exam, so their scores can be compared.

The words in bold are defined in [`GLOSSARY.md`](../../GLOSSARY.md) under "Evaluation". Two decisions have their own records: [ADR 0002](../adr/0002-citation-scoring.md) (why there are two citation scores) and [ADR 0003](../adr/0003-llm-generated-gold-set.md) (why an LLM writes the questions). Read those first.

---

## 1. The big picture

```mermaid
flowchart TD
    subgraph GEN["ragulation eval generate (once)"]
        direction TB
        C[("Corpus, data/processed/<br/>aia.json + gdpr.json: the Units<br/>edges.json: the Cross-references<br/>manifest.json: source hashes")] --> S["Pick seed Units<br/>generate.py"]
        S --> D["Opus drafts a question<br/>10 at once"]
        D --> K{"4 checks pass?"}
        K -- no --> S
    end

    K -- yes --> G[("Gold set<br/>evals/gold/gold.json")]
    K -.- CHK["<b>The 4 checks</b><br/>1. Every cited Unit ID exists in the Corpus<br/>2. The cited Units match the seed Units<br/>(none outside them, none missing)<br/>3. Not a near-copy of an accepted question<br/>(less than 80% word overlap)<br/>4. A second Opus call confirms the text<br/>supports the answer. For Unanswerable:<br/>confirms the Corpus does not answer it"]

    subgraph RUN["ragulation eval run --pipeline name (once per Run)"]
        direction TB
        A["pipeline.answer()<br/>one question at a time<br/>runner.py"] --> SC["Score citations<br/>scoring.py, plain code"]
        A --> J["Judge: correctness + Faithfulness<br/>Haiku, 10 at once<br/>judge.py"]
        SC --> R["Add up the scores<br/>runner.py"]
        J --> R
    end

    G --> A
    R --> OUT[("Report<br/>evals/results/name/time.json + .md<br/>results.py")]
```

The top box makes the exam once. The bottom box runs it, once for each pipeline you want to test. A draft that fails a check is thrown away and the script tries another seed.

This guide says "Opus" for the model that writes questions and "Haiku" for the Judge, because those are the defaults. Both are settings. To use OpenAI, put this in `.env`:

```
OPENAI_API_KEY=...
RAGULATION_CHAT_MODEL=openai:gpt-6.2-sol    # writes the questions
RAGULATION_WORKER_MODEL=openai:gpt-6-luna   # the Judge
```

Keep the Judge the same across Runs you want to compare: a different Judge may grade differently.

Try it (needs an API key for the provider you chose):

```bash
uv run ragulation eval generate              # ~50 questions, ~2-3 Opus calls each
uv run ragulation eval run --pipeline abstain           # no LLM calls at all
uv run ragulation eval run --pipeline oracle --limit 5  # a cheap first try of the Judge
```

---

## 2. The files

The files are listed in the order they're used: first the ones that **make** the exam, then the ones that **run** it, then the shared ones.

| File | What it does, in plain words | Node analogy |
|---|---|---|
| **Making the exam** (`eval generate`) | | |
| `eval/gold.py` | Defines what one question looks like (question, reference answer, Units to cite) and saves/loads the 50 questions in `evals/gold/gold.json`. Also stores a fingerprint of each Unit's text and a Corpus hash, so `eval run` refuses to start if the law text has changed. | zod schemas + a `save()` / `load()` module |
| `eval/generate.py` | Writes the 50 questions: picks starting Units ("seeds") from the Corpus, asks Opus for a question about them, and throws away any draft that fails the four checks. Drafts 10 at a time. | a script using `p-limit(10)` |
| **Running the exam** (`eval run`) | | |
| `eval/runner.py` | Gives every question to one pipeline, scores each answer, times it, counts its cost, and adds up the totals. | Jest running all tests and printing a summary |
| `eval/scoring.py` | Checks the citations: compares the Units the pipeline cited with the Units it should have cited. Gives a Strict score (exact Unit) and an Article-level score (right Article is enough). No LLM involved. | pure functions like `compare(cited, expected)` |
| `eval/judge.py` | Checks the answer with Haiku: does it reach the same conclusion as the reference answer (Correctness), and is every claim backed by the cited text (Faithfulness)? | a service class wrapping an API call |
| `eval/results.py` | Saves the Run as JSON (for code) and a Markdown table (for people) in `evals/results/<pipeline>/`. | a report formatter |
| `eval/progress.py` | Lets the two long commands report "7 of 15 done" while they work. The eval code only calls a function; `cli.py` decides to draw that as progress bars. | an `onProgress` callback |
| `eval/pipelines.py` | Two fake pipelines to test the harness itself: `oracle` always gives the reference answer (should score perfectly), `abstain` always says "I don't know" (should score only on Unanswerable questions). Also maps each name to its pipeline so the CLI can find it. | a plugin map `{ oracle: ..., abstain: ... }` |
| **Shared** | | |
| `llm.py` | Now also counts tokens and cost. Wrap code in `with track_usage() as tracker:` and `tracker.cost_usd` tells you what it cost. Pipelines don't have to do anything. | middleware that counts every request |
| `cli.py` | Adds `ragulation eval generate` and `ragulation eval run`, and loads `.env` on startup. | commander.js sub-commands |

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

### When a model call fails

LangChain turns every provider's errors into its own classes (`ModelAuthenticationError`, `ModelConnectionError`, ...), so `llm.py` can recognise them without importing the Anthropic SDK:

- `is_credentials_error(error)` is true when the API key is missing, empty or rejected. The runner normally records an error and moves on to the next question, but a bad key would fail all 50 questions the same way. So for this error it stops the Run at once instead of writing a report full of zeros.
- `describe_model_error(error)` turns the error into one plain sentence. `cli.py` wraps each command in `with _explain_model_errors():`, so you see `Error: The model API did not accept the API key ...` instead of a 400-line traceback. Any other exception is a bug in our code, so it still shows the full traceback.
- A missing OpenAI key fails even earlier: OpenAI's client refuses to be created without one. `get_chat_model()` converts that into a `ModelAuthenticationError`, so it's handled like any other bad key.
- An empty Anthropic key is a special case. The HTTP client refuses to send the header `Authorization: Bearer ` with nothing after it, so the error looks like a *connection* problem. `is_credentials_error` spots this by looking for "Bearer" in the error's cause chain. (`raise X from Y` stores Y as `X.__cause__`, like `new Error(msg, { cause })` in JS.)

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

### Showing progress

Both commands take minutes, so they show one live bar per step:

```
✓ lookup           ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 15/15 0:01:10 1 rejected, $0.12 so far
⠹ multi-hop        ━━━━━━━━━━━━━━                  7/15 0:00:40 2 rejected, $0.21 so far
```

"Rejected" counts drafts that failed one of the four checks and were replaced. When the command ends, it lists each rejected question with the reason, also when it gives up because too few drafts passed. `eval run` shows two bars: Answering, then Judging.

`generate.py` and `runner.py` know nothing about terminals. They call `on_progress(Progress(step, done, total))`, and `_progress_bars()` in `cli.py` draws it with the `rich` library (like `ora` plus `cli-progress` in Node). Tests pass `on_progress=seen.append` instead and check the collected list. The bars go to stderr, so `ragulation eval run ... > report.txt` still gives a clean file.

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
