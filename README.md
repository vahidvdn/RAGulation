# RAGulation

**Is GraphRAG or Agentic RAG worth the added complexity?** RAGulation answers that question with data.

It is a question-answering assistant over the **EU AI Act** and **GDPR**. It cites the exact article behind every claim, and it runs three retrieval patterns side by side on the same corpus and evaluation set:

| Pattern | How it retrieves |
|---|---|
| **Classic RAG** | Chunks, embeddings, hybrid search and a reranker |
| **GraphRAG** | A Neo4j knowledge graph of articles, cross-references, actors and obligations |
| **Agentic RAG** | A LangGraph agent that picks tools, checks whether evidence is sufficient, re-queries, and abstains when evidence stays weak |

Built with LangChain, LangGraph, Qdrant and Neo4j.

> Status: early work in progress. New to Python? Start with the [learning guides](docs/learn/). See the [roadmap issues](https://github.com/vahidvdn/RAGulation/issues?q=label%3Aroadmap).

## Quick start

Requires [uv](https://docs.astral.sh/uv/) and Docker.

```bash
make install            # uv sync
cp .env.example .env    # then add ANTHROPIC_API_KEY or OPENAI_API_KEY, and pick the models
make up                 # starts Qdrant + Neo4j
make check              # lint + typecheck + tests
make fetch              # download the AI Act + GDPR into data/raw/
make corpus             # parse them into data/processed/
uv run ragulation eval generate                # draft the Gold set (calls the LLM, once)
uv run ragulation eval run --pipeline oracle   # benchmark a pipeline against it
uv run ragulation --help
```

## Layout

```
src/ragulation/
  config.py     # settings (RAGULATION_* env vars)
  llm.py        # provider-agnostic chat/embedding factories
  ingest/       # EUR-Lex parsing + cross-references (Phase 1)
  eval/         # gold set, metrics, runner          (Phase 2)
  pipelines/    # shared Pipeline protocol; classic/graph/agentic (Phases 3-5)
  app/          # Streamlit arena                    (Phase 6)
```

## License

MIT
