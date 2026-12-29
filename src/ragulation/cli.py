"""`ragulation` command-line entry point."""

import hashlib
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated

import typer
from dotenv import load_dotenv

from ragulation import __version__
from ragulation.config import get_settings

app = typer.Typer(no_args_is_help=True, help="RAGulation: Classic vs Graph vs Agentic RAG.")

# A sub-app gives us `ragulation ingest fetch` / `ragulation ingest build`,
# like nested commands in commander.js.
ingest_app = typer.Typer(no_args_is_help=True, help="Build the regulation corpus.")
app.add_typer(ingest_app, name="ingest")
eval_app = typer.Typer(no_args_is_help=True, help="Build the Gold set and benchmark pipelines.")
app.add_typer(eval_app, name="eval")


@app.callback()
def main() -> None:
    """Runs before every command."""
    # Copy `.env` into the process environment (without overriding variables
    # that are already set), so LangChain and the Anthropic SDK see
    # ANTHROPIC_API_KEY and LANGSMITH_* too. pydantic-settings reads `.env`
    # for our own settings only.
    load_dotenv()


@app.command()
def version() -> None:
    """Print the installed version."""
    typer.echo(__version__)


@app.command()
def config() -> None:
    """Print the effective configuration, with secrets masked."""
    for key, value in get_settings().model_dump().items():
        typer.echo(f"{key} = {value}")


@contextmanager
def _explain_model_errors() -> Iterator[None]:
    """Turn a failed model call into a short message instead of a long traceback.

    Used as `with _explain_model_errors(): ...`. Other errors are bugs, so they
    still show the full traceback.
    """
    from ragulation.llm import describe_model_error

    try:
        yield  # the body of the `with` block runs here
    except Exception as error:
        message = describe_model_error(error)
        if message is None:
            raise
        typer.echo(f"Error: {message}", err=True)
        raise typer.Exit(code=1) from error


def _data_dirs() -> tuple[Path, Path]:
    data_dir = Path(get_settings().data_dir)
    return data_dir / "raw", data_dir / "processed"


@ingest_app.command("fetch")
def ingest_fetch() -> None:
    """Download the AI Act and GDPR from EUR-Lex and write the Manifest (needs network)."""
    # Imported here so `ragulation version` doesn't pay for loading httpx.
    from ragulation.ingest.fetch import fetch_sources

    raw_dir, processed_dir = _data_dirs()
    manifest = fetch_sources(raw_dir, processed_dir)
    for source in manifest.sources:
        typer.echo(f"{source.regulation}: {source.url} sha256={source.sha256[:12]}")


@ingest_app.command("build")
def ingest_build() -> None:
    """Parse the downloaded HTML into Units and Cross-references (offline)."""
    from ragulation.ingest.corpus import build_corpus

    raw_dir, processed_dir = _data_dirs()
    corpus = build_corpus(raw_dir, processed_dir)
    resolved = sum(edge.resolved for edge in corpus.edges)
    typer.echo(f"{len(corpus.units)} units, {len(corpus.edges)} edges ({resolved} resolved)")


def _evals_dir() -> Path:
    return Path(get_settings().evals_dir)


@eval_app.command("generate")
def eval_generate(
    # `Annotated[type, typer.Option(...)]` declares a CLI flag, like
    # `.option("--force", "...")` in commander.js.
    force: Annotated[bool, typer.Option(help="Replace an existing Gold set.")] = False,
    seed: Annotated[int, typer.Option(help="Random seed for picking seed Units.")] = 42,
) -> None:
    """Draft the Gold set with the chat model and save it (calls the LLM)."""
    from ragulation.eval.gold import gold_path, save_gold

    path = gold_path(_evals_dir())
    # Checked before anything else, so a mistaken run costs nothing.
    if path.exists() and not force:
        typer.echo(
            f"{path} already exists. Regenerating replaces every question and makes "
            "earlier Runs incomparable. Pass --force if you really want that.",
            err=True,
        )
        raise typer.Exit(code=1)

    from ragulation.eval.generate import LLMDrafter, generate_gold
    from ragulation.ingest.corpus import load_corpus
    from ragulation.llm import track_usage

    settings = get_settings()
    if settings.chat_model == settings.worker_model:
        # ADR 0003: the Judge must not grade questions its own model wrote.
        typer.echo(
            "RAGULATION_CHAT_MODEL and RAGULATION_WORKER_MODEL are the same model. "
            "The Gold set must be drafted by a different model than the Judge (ADR 0003).",
            err=True,
        )
        raise typer.Exit(code=1)

    _, processed_dir = _data_dirs()
    corpus = load_corpus(processed_dir)
    with _explain_model_errors(), track_usage() as usage:
        gold = generate_gold(corpus, LLMDrafter(), model=settings.chat_model, seed=seed)
    save_gold(gold, path)
    typer.echo(f"{len(gold.questions)} questions -> {path} (cost ${usage.cost_usd:.2f})")


@eval_app.command("run")
def eval_run(
    pipeline: Annotated[str, typer.Option(help="Pipeline name, e.g. oracle or abstain.")],
    limit: Annotated[int | None, typer.Option(help="Only run the first N questions.")] = None,
) -> None:
    """Run a pipeline over the Gold set and write the results (Markdown and JSON)."""
    from ragulation.eval.gold import check_matches_corpus, gold_path, load_gold
    from ragulation.eval.judge import LLMJudge
    from ragulation.eval.pipelines import PIPELINES
    from ragulation.eval.results import write_results
    from ragulation.eval.runner import run_pipeline
    from ragulation.ingest.corpus import load_corpus

    if pipeline not in PIPELINES:
        typer.echo(f"Unknown pipeline {pipeline!r}. Choose from: {', '.join(PIPELINES)}", err=True)
        raise typer.Exit(code=1)

    path = gold_path(_evals_dir())
    if not path.exists():
        typer.echo(f"No Gold set at {path}. Run `ragulation eval generate` first.", err=True)
        raise typer.Exit(code=1)
    gold = load_gold(path)
    _, processed_dir = _data_dirs()
    corpus = load_corpus(processed_dir)
    try:
        check_matches_corpus(gold, corpus)
    except ValueError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=1) from error

    with _explain_model_errors():
        result = run_pipeline(
            PIPELINES[pipeline](gold), gold, corpus.units, LLMJudge(), limit=limit
        )
    settings = get_settings()
    # `model_copy(update=...)` returns a changed copy, like `{...result, models: ...}`.
    result = result.model_copy(
        update={
            "gold_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "models": {"chat": settings.chat_model, "judge": settings.worker_model},
        }
    )
    json_path, md_path = write_results(result, _evals_dir() / "results")
    typer.echo(md_path.read_text())
    typer.echo(f"Wrote {json_path} and {md_path}")


if __name__ == "__main__":
    app()
