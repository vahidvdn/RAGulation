"""The real Judge on the tiny Gold set. Needs an API key for the worker model, so it's opt-in:

uv run pytest -m integration
"""

from collections.abc import Iterator

import pytest
from dotenv import dotenv_values

from ragulation.config import get_settings
from ragulation.eval.gold import GoldSet
from ragulation.eval.judge import LLMJudge
from ragulation.eval.pipelines import OraclePipeline
from ragulation.eval.runner import run_pipeline
from ragulation.ingest.models import Unit


@pytest.fixture
def real_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Load `.env` for this test only; monkeypatch restores the old values after it."""
    for key, value in dotenv_values(".env").items():
        if value and not key.startswith(("LANGSMITH_", "LANGCHAIN_")):
            monkeypatch.setenv(key, value)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.mark.integration
@pytest.mark.usefixtures("real_env")
def test_oracle_with_the_real_judge(gold: GoldSet, units: dict[str, Unit]) -> None:
    result = run_pipeline(OraclePipeline(gold), gold, units, LLMJudge())
    assert result.summary.errors == 0
    # The oracle repeats the reference answer, so the Judge should agree.
    assert result.summary.overall.correctness == 1.0
    assert result.summary.judge_cost_usd > 0
