"""A Run end to end: built-in pipelines, a fake Judge, no LLM calls."""

import itertools

import pytest
from fakes import FakeJudge
from langchain_core.exceptions import ModelAuthenticationError

from ragulation.eval.gold import GoldSet
from ragulation.eval.judge import CorrectnessVerdict
from ragulation.eval.pipelines import AbstainPipeline, OraclePipeline
from ragulation.eval.progress import Progress
from ragulation.eval.runner import run_pipeline
from ragulation.ingest.models import Unit
from ragulation.pipelines import Answer, Citation


def test_oracle_scores_full_marks(gold: GoldSet, units: dict[str, Unit], judge: FakeJudge) -> None:
    result = run_pipeline(OraclePipeline(gold), gold, units, judge)
    overall = result.summary.overall
    assert overall.strict_precision == 1.0
    assert overall.strict_recall == 1.0
    assert overall.article_precision == 1.0
    assert overall.article_recall == 1.0
    assert overall.correctness == 1.0
    assert overall.faithfulness == 1.0
    assert result.summary.correct_abstention_rate == 1.0
    assert result.summary.false_abstention_rate == 0.0
    assert result.summary.errors == 0


def test_abstain_only_scores_on_unanswerable(
    gold: GoldSet, units: dict[str, Unit], judge: FakeJudge
) -> None:
    result = run_pipeline(AbstainPipeline(), gold, units, judge)
    summary = result.summary
    assert summary.correct_abstention_rate == 1.0
    assert summary.false_abstention_rate == 1.0
    assert summary.overall.strict_recall == 0.0
    assert summary.overall.article_precision == 0.0
    assert summary.overall.correctness == 0.0
    assert summary.overall.faithfulness == 0.0
    # Nothing to judge: every answerable question was abstained on.
    assert judge.calls == []


def test_unanswerable_questions_skip_the_judge(
    gold: GoldSet, units: dict[str, Unit], judge: FakeJudge
) -> None:
    run_pipeline(OraclePipeline(gold), gold, units, judge)
    assert not any("fine in euros" in call for call in judge.calls)


class _FlakyPipeline:
    """Fails on the cross-regulation question, answers the rest without citations."""

    name = "flaky"

    def answer(self, question: str) -> Answer:
        if "biometric" in question:
            raise RuntimeError("retriever exploded")
        return Answer(text="It is prohibited.")


def test_an_error_on_one_question_does_not_stop_the_run(
    gold: GoldSet, units: dict[str, Unit], judge: FakeJudge
) -> None:
    result = run_pipeline(_FlakyPipeline(), gold, units, judge)
    assert len(result.rows) == 3
    failed = next(row for row in result.rows if row.question_id == "cross-regulation-001")
    assert failed.error is not None and "retriever exploded" in failed.error
    assert failed.correctness == 0.0
    assert failed.strict_recall == 0.0
    assert result.summary.errors == 1


def test_no_citations_means_zero_faithfulness_without_asking_the_judge(
    gold: GoldSet, units: dict[str, Unit], judge: FakeJudge
) -> None:
    result = run_pipeline(_FlakyPipeline(), gold, units, judge)
    lookup = next(row for row in result.rows if row.question_id == "lookup-001")
    assert lookup.faithfulness == 0.0
    assert not any(call.startswith("faithfulness") for call in judge.calls)


class _SelfTimingPipeline:
    """Claims it took 0 seconds; the harness must not believe it."""

    name = "self-timing"

    def answer(self, question: str) -> Answer:
        answer = Answer(text="x", citations=[Citation(unit_id="AIA.Art5")])
        answer.usage.latency_s = 0.0
        return answer


def test_the_harness_measures_latency_itself(
    gold: GoldSet, units: dict[str, Unit], judge: FakeJudge
) -> None:
    # A fake clock: each call returns the next number, so every answer "takes" 2.5 s.
    ticks = itertools.count(start=0.0, step=2.5)
    result = run_pipeline(_SelfTimingPipeline(), gold, units, judge, clock=lambda: next(ticks))
    assert all(row.latency_s == 2.5 for row in result.rows)


def test_limit_runs_only_the_first_questions(
    gold: GoldSet, units: dict[str, Unit], judge: FakeJudge
) -> None:
    result = run_pipeline(AbstainPipeline(), gold, units, judge, limit=2)
    assert [row.question_id for row in result.rows] == ["lookup-001", "cross-regulation-001"]


class _NoKeyJudge(FakeJudge):
    def correctness(self, question: str, reference_answer: str, answer: str) -> CorrectnessVerdict:
        raise ModelAuthenticationError("invalid x-api-key")


def test_a_rejected_api_key_stops_the_run_instead_of_scoring_zero(
    gold: GoldSet, units: dict[str, Unit]
) -> None:
    # Every other call would fail the same way, so a report full of zeros is useless.
    with pytest.raises(ModelAuthenticationError):
        run_pipeline(OraclePipeline(gold), gold, units, _NoKeyJudge())


class _NoKeyPipeline:
    def answer(self, question: str) -> Answer:
        raise ModelAuthenticationError("invalid x-api-key")


def test_a_rejected_api_key_in_the_pipeline_stops_the_run(
    gold: GoldSet, units: dict[str, Unit], judge: FakeJudge
) -> None:
    with pytest.raises(ModelAuthenticationError):
        run_pipeline(_NoKeyPipeline(), gold, units, judge)


def test_reports_progress_for_answering_and_judging(
    gold: GoldSet, units: dict[str, Unit], judge: FakeJudge
) -> None:
    seen: list[Progress] = []
    run_pipeline(OraclePipeline(gold), gold, units, judge, on_progress=seen.append)
    total = len(gold.questions)
    to_judge = sum(q.category != "unanswerable" for q in gold.questions)
    assert seen == [
        *(Progress("Answering", n, total) for n in range(total + 1)),
        *(Progress("Judging", n, to_judge) for n in range(to_judge + 1)),
    ]
