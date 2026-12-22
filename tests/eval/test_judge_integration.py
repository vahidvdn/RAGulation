"""The real Judge on the tiny Gold set. Needs Anthropic credentials, so it's opt-in:

uv run pytest -m integration
"""

import pytest

from ragulation.eval.gold import GoldSet
from ragulation.eval.judge import LLMJudge
from ragulation.eval.pipelines import OraclePipeline
from ragulation.eval.runner import run_pipeline
from ragulation.ingest.models import Unit


@pytest.mark.integration
def test_oracle_with_the_real_judge(gold: GoldSet, units: dict[str, Unit]) -> None:
    result = run_pipeline(OraclePipeline(gold), gold, units, LLMJudge())
    assert result.summary.errors == 0
    # The oracle repeats the reference answer, so the Judge should agree.
    assert result.summary.overall.correctness == 1.0
    assert result.summary.judge_cost_usd > 0
