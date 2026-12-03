"""`ragulation` command-line entry point."""

import typer

from ragulation import __version__
from ragulation.config import get_settings

app = typer.Typer(no_args_is_help=True, help="RAGulation: Classic vs Graph vs Agentic RAG.")


@app.command()
def version() -> None:
    """Print the installed version."""
    typer.echo(__version__)


@app.command()
def config() -> None:
    """Print the effective configuration, with secrets masked."""
    for key, value in get_settings().model_dump().items():
        typer.echo(f"{key} = {value}")


if __name__ == "__main__":
    app()
