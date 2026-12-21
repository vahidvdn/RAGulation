"""`ragulation` command-line entry point."""

from pathlib import Path

import typer

from ragulation import __version__
from ragulation.config import get_settings

app = typer.Typer(no_args_is_help=True, help="RAGulation: Classic vs Graph vs Agentic RAG.")

# A sub-app gives us `ragulation ingest fetch` / `ragulation ingest build`,
# like nested commands in commander.js.
ingest_app = typer.Typer(no_args_is_help=True, help="Build the regulation corpus.")
app.add_typer(ingest_app, name="ingest")


@app.command()
def version() -> None:
    """Print the installed version."""
    typer.echo(__version__)


@app.command()
def config() -> None:
    """Print the effective configuration, with secrets masked."""
    for key, value in get_settings().model_dump().items():
        typer.echo(f"{key} = {value}")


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


if __name__ == "__main__":
    app()
