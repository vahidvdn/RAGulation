"""Run one pipeline over the Gold set and score every answer.

A Run has two phases:

1. **Answer**, one question at a time. Latency is a score, and parallel
   requests would add rate-limit waiting to it, hurting pipelines that make
   many calls (Agentic RAG) the most.
2. **Judge**, up to `max_workers` questions at once. The Judge's time isn't
   scored, so parallelism here is free speed.
"""

import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

from ragulation.eval.gold import CATEGORIES, GoldQuestion, GoldSet
from ragulation.eval.judge import Judge
from ragulation.eval.progress import OnProgress, Progress, ignore_progress
from ragulation.eval.results import ResultRow, RunResult, RunSummary, Scores
from ragulation.eval.scoring import SCORING_VERSION, score_citations
from ragulation.ingest.corpus import full_text
from ragulation.ingest.models import Unit
from ragulation.llm import UsageTracker, is_credentials_error, track_usage
from ragulation.pipelines import Answer, Pipeline, Usage


def run_pipeline(
    pipeline: Pipeline,
    gold: GoldSet,
    units: dict[str, Unit],
    judge: Judge,
    *,  # everything after `*` must be passed by name: run_pipeline(..., limit=5)
    limit: int | None = None,
    max_workers: int = 10,
    clock: Callable[[], float] = time.perf_counter,
    on_progress: OnProgress = ignore_progress,
) -> RunResult:
    started_at = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    questions = gold.questions[:limit] if limit else gold.questions

    on_progress(Progress("Answering", 0, len(questions)))
    rows: list[ResultRow] = []
    for question in questions:
        rows.append(_answer(pipeline, question, clock))
        on_progress(Progress("Answering", len(rows), len(questions)))
    judge_usage = _judge_all(rows, questions, units, judge, max_workers, on_progress)

    return RunResult(
        pipeline=pipeline.name,
        started_at=started_at,
        scoring_version=SCORING_VERSION,
        gold_schema_version=gold.schema_version,
        gold_generated_at=gold.generated_at,
        limit=limit,
        rows=rows,
        summary=summarize(rows, judge_usage),
    )


def _answer(pipeline: Pipeline, question: GoldQuestion, clock: Callable[[], float]) -> ResultRow:
    """Ask one question, time it, count its tokens, and score its citations."""
    row = ResultRow(
        question_id=question.id, question_version=question.version, category=question.category
    )
    answer: Answer | None = None
    with track_usage() as tracker:
        start = clock()
        try:
            answer = pipeline.answer(question.question)
        except Exception as error:  # one bad question must not stop the Run...
            if is_credentials_error(error):
                raise  # ...but a missing API key would fail every question the same way
            row.error = f"{type(error).__name__}: {error}"
        latency_s = clock() - start

    # The harness measures usage itself and overwrites whatever the pipeline
    # reported, so every pipeline is measured the same way.
    usage = Usage(
        input_tokens=tracker.input_tokens,
        output_tokens=tracker.output_tokens,
        cost_usd=tracker.cost_usd,
        latency_s=latency_s,
    )
    if answer is not None:
        answer.usage = usage
        row.answer = answer.text
        row.citations = [citation.unit_id for citation in answer.citations]
        row.abstained = answer.abstained
    row.input_tokens = usage.input_tokens
    row.output_tokens = usage.output_tokens
    row.cost_usd = usage.cost_usd
    row.latency_s = usage.latency_s

    if question.category == "unanswerable":
        return row  # only `abstained` matters; every score stays None
    if row.error or row.abstained:
        _zero_scores(row)
        return row
    scores = score_citations(row.citations, question.expected_ids)
    row.strict_precision = scores.strict_precision
    row.strict_recall = scores.strict_recall
    row.article_precision = scores.article_precision
    row.article_recall = scores.article_recall
    return row


def _zero_scores(row: ResultRow) -> None:
    # `a = b = 0.0` sets both names to the same value.
    row.strict_precision = row.strict_recall = 0.0
    row.article_precision = row.article_recall = 0.0
    row.correctness = row.faithfulness = 0.0


def _judge_all(
    rows: list[ResultRow],
    questions: list[GoldQuestion],
    units: dict[str, Unit],
    judge: Judge,
    max_workers: int,
    on_progress: OnProgress,
) -> UsageTracker:
    """Fill in correctness and Faithfulness for every row that needs them."""
    # `zip` pairs items up, like iterating two arrays with one index.
    pending = [(row, q) for row, q in zip(rows, questions, strict=True) if row.correctness is None]
    pending = [(row, q) for row, q in pending if q.category != "unanswerable"]

    def judge_one(row: ResultRow, question: GoldQuestion) -> UsageTracker:
        # Each worker thread tracks its own usage; we add them up afterwards.
        with track_usage() as usage:
            try:
                verdict = judge.correctness(
                    question.question, question.reference_answer, row.answer
                )
                row.correctness = verdict.score
                row.correctness_reason = verdict.reason
                cited = {c: full_text(c, units) for c in row.citations if c in units}
                # Nothing citable means nothing can be supported: no Judge call needed.
                row.faithfulness = judge.faithfulness(row.answer, cited).score if cited else 0.0
            except Exception as error:
                if is_credentials_error(error):
                    raise  # stops the Run; `pool.map` re-raises it in the main thread
                row.error = f"Judge failed: {type(error).__name__}: {error}"
                # Count what couldn't be graded as 0. Leaving it None would drop
                # the question from the averages and make a Judge outage look good.
                if row.correctness is None:
                    row.correctness = 0.0
                if row.faithfulness is None:
                    row.faithfulness = 0.0
        return usage

    total = UsageTracker()
    on_progress(Progress("Judging", 0, len(pending)))
    # A pool of worker threads, like `p-limit(max_workers)` in Node. `pool.map`
    # runs `judge_one` on each pair and gives back the results in order.
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        # `judge_one(*pair)` spreads the (row, question) tuple into two
        # arguments, like `judgeOne(...pair)` in JS.
        results = pool.map(lambda pair: judge_one(*pair), pending)
        for done, usage in enumerate(results, start=1):
            for model, (input_tokens, output_tokens) in usage.by_model.items():
                total.add(model, input_tokens, output_tokens)
            on_progress(Progress("Judging", done, len(pending)))
    return total


def summarize(rows: list[ResultRow], judge_usage: UsageTracker) -> RunSummary:
    answerable = [row for row in rows if row.category != "unanswerable"]
    unanswerable = [row for row in rows if row.category == "unanswerable"]
    by_category: dict[str, Scores] = {
        category: _scores([row for row in rows if row.category == category])
        for category in CATEGORIES
        if any(row.category == category for row in rows)
    }
    return RunSummary(
        overall=_scores(rows),
        by_category=by_category,
        errors=sum(row.error is not None for row in rows),
        correct_abstention_rate=_mean([float(row.abstained) for row in unanswerable]),
        false_abstention_rate=_mean([float(row.abstained) for row in answerable]),
        judge_input_tokens=judge_usage.input_tokens,
        judge_output_tokens=judge_usage.output_tokens,
        judge_cost_usd=judge_usage.cost_usd,
    )


def _scores(rows: list[ResultRow]) -> Scores:
    def mean_of(field: str) -> float | None:
        # `getattr(row, "strict_recall")` is `row.strict_recall`, with the name as
        # a string. `(v := ...)` (the "walrus") assigns and tests in one go.
        return _mean([v for row in rows if (v := getattr(row, field)) is not None])

    return Scores(
        questions=len(rows),
        strict_precision=mean_of("strict_precision"),
        strict_recall=mean_of("strict_recall"),
        article_precision=mean_of("article_precision"),
        article_recall=mean_of("article_recall"),
        correctness=mean_of("correctness"),
        faithfulness=mean_of("faithfulness"),
        mean_latency_s=_mean([row.latency_s for row in rows]) or 0.0,
        input_tokens=sum(row.input_tokens for row in rows),
        output_tokens=sum(row.output_tokens for row in rows),
        cost_usd=sum(row.cost_usd for row in rows),
    )


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None
