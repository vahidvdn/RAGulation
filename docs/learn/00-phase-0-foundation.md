# Phase 0: Foundation, explained

This guide walks through every file Phase 0 added and the Python ideas behind each one. Where it helps, it compares them with the TypeScript and Node equivalents you already know.

Read it with the code open beside you.

---

## 1. The Python toolchain, mapped to Node

| What | Node / TypeScript | Python (this repo) |
|---|---|---|
| Runtime version file | `.nvmrc` | `.python-version` (says `3.12`) |
| Project manifest | `package.json` | `pyproject.toml` |
| Lockfile | `package-lock.json` | `uv.lock` |
| Package manager | npm / pnpm | **uv** |
| Install dependencies | `npm install` | `uv sync` |
| Run a local binary | `npx eslint` | `uv run ruff` |
| `node_modules/` | per project | `.venv/` (the "virtual environment") |
| Linter + formatter | ESLint + Prettier | **ruff** (does both) |
| Type checker | `tsc --noEmit` | **mypy** |
| Test runner | Jest / Vitest | **pytest** |
| Git hooks | Husky + lint-staged | **pre-commit** |

### Why a virtual environment (`.venv/`)?

Python installs packages globally by default. That means two projects that need different versions of the same library would clash. A virtual environment is a private folder of packages for one project, much like `node_modules`.

`uv` creates and manages `.venv/` for you. Never install anything with plain `pip install`; always use `uv add <pkg>` (the equivalent of `npm install <pkg>`) or `uv sync`.

### Why `uv run`?

`uv run pytest` runs `pytest` from inside `.venv/`, the way `npx` runs a binary from `node_modules/.bin`. You don't have to "activate" anything.

---

## 2. `pyproject.toml`: the `package.json` of Python

```toml
[project]
name = "ragulation"
requires-python = ">=3.12"
dependencies = [ "langchain>=1.0", ... ]   # like "dependencies"
```

- **`[project.scripts]`**: `ragulation = "ragulation.cli:app"` creates a `ragulation` command. It means "call the object `app` in the module `ragulation/cli.py`". This is like the `"bin"` field in `package.json`.
- **`[dependency-groups] dev`**: the equivalent of `devDependencies`.
- **`[build-system]` / `[tool.hatch...]`**: tell Python how to package the code. You can mostly ignore these.
- **`[tool.ruff]`, `[tool.mypy]`, `[tool.pytest...]`**: configuration for each tool. Python keeps it all in one file instead of `.eslintrc`, `tsconfig.json` and so on.
  - `mypy strict = true` is like `"strict": true` in `tsconfig.json`.
  - The pytest `markers` setting defines an `integration` tag. Tests tagged with it (the ones that would call real LLMs or databases) are **skipped by default**, so `make check` stays fast and free.

---

## 3. The `src/` layout and packages

```
src/ragulation/
  __init__.py
  config.py
  llm.py
  cli.py
  pipelines/
    __init__.py
    base.py
  ingest/ eval/ app/   (empty placeholders for later phases)
```

- A **module** is one `.py` file. A **package** is a folder containing an `__init__.py` file.
- `__init__.py` runs when the package is imported, much like `index.ts` in a folder. In `pipelines/__init__.py` we **re-export** names:

  ```python
  from ragulation.pipelines.base import Answer, Citation, Pipeline, Usage
  __all__ = ["Answer", "Citation", "Pipeline", "Usage"]
  ```

  So other code can write `from ragulation.pipelines import Answer`, the same as `export { Answer } from "./base"` in a TS barrel file. `__all__` lists the public names.
- Imports in Python are `from <module path> import <name>`. The path uses dots instead of slashes: `ragulation.pipelines.base` is `src/ragulation/pipelines/base.py`.
- `py.typed` is an empty marker file. It tells type checkers "this package ships type hints", which is roughly like shipping `.d.ts` files.

---

## 4. `config.py`: settings from environment variables

```python
class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RAGULATION_", env_file=".env", ...)
    chat_model: str = "anthropic:claude-opus-5-5"
    neo4j_password: SecretStr = SecretStr("ragulation")
    agent_max_steps: int = Field(default=6, ge=1)
```

New Python ideas in this file:

- **`class Settings(BaseSettings)`**: a class that *inherits* from `BaseSettings`. The TS equivalent is `class Settings extends BaseSettings`.
- **Type hints**: `chat_model: str = "..."` means "a field of type `str` with a default value". This is TS's `chatModel: string = "..."`. Python uses `snake_case` for variables and functions, and `PascalCase` for classes.
- **pydantic** is the library behind this. Think of it as **Zod built into a class**. It reads `RAGULATION_CHAT_MODEL` from the environment (or `.env`), **converts it to the declared type** (for example `"3"` becomes `3` for an `int`), and **validates it** (`ge=1` means ≥ 1). If validation fails, the program stops with a clear error.
- **`SecretStr`** hides the value when printed (`**********`), so passwords don't leak into logs.
- **`@lru_cache`** above `get_settings()` is a **decorator**: a function that wraps another function. This one caches the result, so `.env` is read only once and every later call returns the same `Settings` object (a simple singleton).

Try it:

```bash
uv run ragulation config
RAGULATION_AGENT_MAX_STEPS=0 uv run ragulation config   # fails validation (ge=1)
```

---

## 5. `llm.py`: one place to create models

```python
def get_chat_model(model: str | None = None, **kwargs: Any) -> Any:
    from langchain.chat_models import init_chat_model
    settings = get_settings()
    return init_chat_model(model or settings.chat_model, **kwargs)
```

- **`str | None = None`** is an optional parameter, like `model?: string` in TS.
- **`**kwargs`** collects any extra *keyword arguments* into a dict and passes them on. It is like `...options` in a JS function. Python calls can name their arguments, as in `f(x=1, y=2)`, which is common style.
- **`model or settings.chat_model`** works like JS `model || settings.chatModel`.
- **The import inside the function** is deliberate. It loads LangChain only when a model is actually needed, which keeps the CLI and tests fast.
- **Why this file exists:** `init_chat_model("anthropic:claude-opus-5-5")` is LangChain's way to create a chat model from a `"provider:model"` string. Because every pipeline gets its model from here, you can try another model by changing **one environment variable**, with no code changes. For a benchmarking project, that matters.

### What are "embeddings", and why the default?

An **embedding** turns a piece of text into a list of numbers (a vector, for example 384 numbers), so that **texts with similar meaning get similar numbers**. Classic RAG uses this to find the regulation paragraphs closest in meaning to a question. The vectors live in **Qdrant**, the vector database.

Claude, the model that *writes answers*, does not produce embeddings, so a separate model does that job. I chose **`all-MiniLM-L6-v2`**, a small, free model that runs **on your own laptop**:

- No extra account or API key.
- No cost per call, so you can rebuild the index as often as you like while learning.
- It is good enough for a baseline. Comparing embedding models later is itself a useful experiment.

One downside: it needs PyTorch, which is about 1 GB. So the package will be installed in Phase 3, the first time it's actually used.

---

## 6. `pipelines/base.py`: the contract all three RAG types follow

```python
class Answer(BaseModel):
    text: str
    citations: list[Citation] = Field(default_factory=list)
    abstained: bool = False
    ...

@runtime_checkable
class Pipeline(Protocol):
    name: str
    def answer(self, question: str) -> Answer: ...
```

- **`BaseModel`** (pydantic) makes a typed, validated data object, like a TS `interface` combined with a Zod schema.
- **`list[Citation]`** is TS's `Citation[]`.
- **`Field(default_factory=list)`**: each `Answer` gets its *own* new empty list. Python has a well-known trap here: writing `= []` directly in a normal function or class would share **one** list between all instances. `default_factory` avoids it.
- **`Protocol`** is Python's version of a **TS interface**. Like TS, it is *structural*: any class that has a `name` and an `answer(question) -> Answer` method counts as a `Pipeline`, with no `implements` keyword needed. `@runtime_checkable` also makes `isinstance(obj, Pipeline)` work at runtime.
- **`self`** is Python's explicit `this`. Every method lists it as its first parameter.
- **`...`** (literally three dots) in a method body means "no body here". It is used in protocols and stubs.

**Why this matters for the project:** Classic, Graph and Agentic RAG will all return the same `Answer` shape, with citations, token usage and latency. That is what lets the evaluation in Phase 2 compare them fairly.

---

## 7. `cli.py`: the `ragulation` command

```python
app = typer.Typer(...)

@app.command()
def version() -> None:
    typer.echo(__version__)
```

**Typer** turns plain functions into CLI commands, similar to `commander` or `yargs` in Node. The decorator `@app.command()` registers the function. Its name becomes the subcommand, so `uv run ragulation version` calls this function.

`if __name__ == "__main__":` means "only run this when the file is executed directly, not when it's imported". It is Python's version of `if (require.main === module)`.

---

## 8. Tests (`tests/`)

pytest finds files named `test_*.py` and functions named `test_*`, then runs them. Checks use a plain `assert`; there is no `expect(...)`.

```python
def test_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAGULATION_CHAT_MODEL", "anthropic:claude-sonnet-5-5")
    s = Settings(_env_file=None)
    assert s.chat_model == "anthropic:claude-sonnet-5-5"
```

- **`monkeypatch`** is a **fixture**. pytest sees the parameter name and *injects* a helper automatically (a form of dependency injection). This one sets environment variables and undoes the change after the test. The Jest equivalent is setting `process.env` in a test and restoring it afterwards.
- `Settings(_env_file=None)` ignores your real `.env`, so the test doesn't depend on your machine.
- `test_pipeline_contract.py` writes a tiny fake `EchoPipeline` and checks that it satisfies the `Pipeline` protocol. It shows the protocol in action.

Run the tests with `make test`, or `uv run pytest -v` for verbose output.

---

## 9. Infrastructure files

- **`docker-compose.yml`** starts two databases:
  - **Qdrant** (port 6333) stores the embedding vectors for Classic RAG. It has a web UI at http://localhost:6333/dashboard.
  - **Neo4j** (ports 7474 and 7687) stores the knowledge graph for GraphRAG. It has a web UI at http://localhost:7474 (user `neo4j`, password `ragulation`).
  - The `healthcheck` blocks let `docker compose up --wait` (used by `make up`) wait until both databases are ready.
- **`Makefile`** holds short aliases, like `"scripts"` in `package.json`. Run `make check` before every commit.
- **`.env.example`**: copy it to `.env` and add your credentials there. `.env` is git-ignored, so it never gets committed.
- **`.pre-commit-config.yaml`**: like Husky. After a one-time `uv run pre-commit install`, every `git commit` runs ruff and mypy first.
- **`.github/workflows/ci.yml`** runs lint, type checks and tests on every push and PR. A second job checks that the databases start.
- **`CLAUDE.md`**: instructions for AI coding agents working in this repo.
- **`.claude/skills/` + `skills-lock.json`**: the agent skills this repo's workflow uses (triage, grilling, TDD, review, PRs), copied from [Matt Pocock's skills](https://github.com/mattpocock/skills) under the MIT license in `.claude/skills/LICENSE`. `skills-lock.json` pins the upstream commit, like `package-lock.json`.

---

## 10. Exercises (about 15 minutes)

1. Run `make install`, `make check` and `uv run ragulation --help`.
2. Add a `hello` command to `cli.py` that takes a `name: str` argument and prints `Hello, <name>`. Typer turns the parameter into a CLI argument automatically, so `uv run ragulation hello Vahid` should work.
3. Write a test for it in `tests/test_cli.py`, modelled on `test_version`.
4. Break a type on purpose, for example `chat_model: str = 42`, run `make typecheck`, read the mypy error, then undo it.
5. Run `make up`, open the two web UIs above, then run `make down`.

## Glossary

- **RAG (Retrieval-Augmented Generation):** find relevant text first, then let the LLM answer *using* that text.
- **Embedding:** text turned into a vector of numbers. Texts with similar meaning have nearby vectors.
- **Vector database (Qdrant):** stores vectors and finds the nearest ones to a query quickly.
- **Knowledge graph (Neo4j):** stores *things* (articles, actors, obligations) and the *relationships* between them.
- **Agent (LangGraph):** an LLM in a loop that decides which tool to call next and when to stop.
