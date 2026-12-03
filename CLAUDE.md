# RAGulation

A Q&A assistant over the EU AI Act and GDPR that benchmarks Classic RAG, GraphRAG and Agentic RAG against each other. The roadmap lives in GitHub issues labelled `roadmap`.

## Commands

- `make check` runs ruff, mypy (strict) and pytest. Run it before every commit.
- `make up` / `make down` start and stop Qdrant and Neo4j.
- Use `uv run <cmd>` to run anything. Never use bare `pip`.

## Conventions

- Every pipeline implements `ragulation.pipelines.Pipeline` and returns an `Answer`. Pipelines are compared only through this interface.
- Get models only through `ragulation.llm` factories. Never import a provider SDK inside a pipeline.
- Regulation units have stable IDs such as `AIA.Art6.2` and `GDPR.Art4.1`. Citations always use these IDs.
- Unit tests make no network or LLM calls. Mark tests that do with `@pytest.mark.integration`.

## Learning goal

The maintainer is new to Python, and learning is this repo's main goal for now.
- Prefer clear, explicit code over clever code. Add a short comment when a Python idiom isn't obvious.
- Explain new concepts with TypeScript/Node analogies.
- Each phase adds a guide under `docs/learn/` explaining its files and concepts. Keep it in sync with the code.
- For technical choices the maintainer can't judge yet, decide and explain why in plain words.
