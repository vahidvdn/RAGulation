"""Test-wide setup."""

import os

import pytest

# Unit tests never send traces to LangSmith, even if a developer's shell or
# `.env` turns tracing on. `load_dotenv` (in the CLI) doesn't override this.
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"  # the older name for the same switch


@pytest.fixture(autouse=True)
def _ignore_dotenv(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stop CLI tests from copying your real `.env` (keys, models) into every later test."""
    monkeypatch.setattr("ragulation.cli.load_dotenv", lambda: None)
