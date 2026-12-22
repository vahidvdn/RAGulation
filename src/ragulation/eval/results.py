"""The shape of a Run's results, and writing them as JSON and Markdown.

Results go to `evals/results/<pipeline>/<timestamp>.json` (every row) and
`.md` (the summary table), both committed. The Arena (Phase 6) reads the JSON.
"""

from pathlib import Path

from pydantic import BaseModel, Field

from ragulation.eval.gold import Category


class ResultRow(BaseModel):
    """One Gold question: what the pipeline said, and every score.

    A score is `None` when it doesn't apply, e.g. citation scores for an
    Unanswerable question.
    """

    question_id: str
    question_version: int
    category: Category
    answer: str = ""
    citations: list[str] = Field(default_factory=list)
    abstained: bool = False
    error: str | None = None

    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0

    strict_precision: float | None = None
    strict_recall: float | None = None
    article_precision: float | None = None
    article_recall: float | None = None
    correctness: float | None = None
    correctness_reason: str | None = None
    faithfulness: float | None = None


class Scores(BaseModel):
    """Averages over a group of rows (one category, or all of them)."""

    questions: int
    strict_precision: float | None
    strict_recall: float | None
    article_precision: float | None
    article_recall: float | None
    correctness: float | None
    faithfulness: float | None
    mean_latency_s: float
    input_tokens: int
    output_tokens: int
    cost_usd: float


class RunSummary(BaseModel):
    overall: Scores
    by_category: dict[str, Scores]
    errors: int
    # Share of Unanswerable questions the pipeline abstained on (higher is better).
    correct_abstention_rate: float | None
    # Share of answerable questions it abstained on (lower is better).
    false_abstention_rate: float | None
    # What grading cost. Kept apart so it never counts against the pipeline.
    judge_input_tokens: int
    judge_output_tokens: int
    judge_cost_usd: float


class RunResult(BaseModel):
    """The contents of one results JSON file."""

    pipeline: str
    started_at: str  # ISO 8601, UTC
    scoring_version: int
    gold_schema_version: int
    gold_generated_at: str
    gold_sha256: str = ""
    models: dict[str, str] = Field(default_factory=dict)
    limit: int | None = None
    rows: list[ResultRow]
    summary: RunSummary


def write_results(result: RunResult, results_dir: Path) -> tuple[Path, Path]:
    """Write `<timestamp>.json` and `<timestamp>.md`; return both paths."""
    folder = results_dir / result.pipeline
    folder.mkdir(parents=True, exist_ok=True)
    # "2026-12-22T10:30:00Z" -> "2026-12-22T10-30-00Z": colons aren't allowed in Windows file names.
    stem = result.started_at.replace(":", "-")
    json_path = folder / f"{stem}.json"
    md_path = folder / f"{stem}.md"
    json_path.write_text(result.model_dump_json(indent=2) + "\n")
    md_path.write_text(to_markdown(result))
    return json_path, md_path


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def to_markdown(result: RunResult) -> str:
    summary = result.summary
    lines = [
        f"# Run: `{result.pipeline}`",
        "",
        f"- Started: {result.started_at}",
        f"- Gold set generated: {result.gold_generated_at} (schema v{result.gold_schema_version})",
        f"- Scoring version: {result.scoring_version}",
        f"- Models: {', '.join(f'{k}={v}' for k, v in result.models.items()) or 'n/a'}",
        f"- Questions: {summary.overall.questions}"
        + (f" (limited to {result.limit})" if result.limit else ""),
        f"- Errors: {summary.errors}",
        f"- Correct abstention: {_fmt(summary.correct_abstention_rate)}"
        f" · False abstention: {_fmt(summary.false_abstention_rate)}",
        f"- Judge cost: ${summary.judge_cost_usd:.4f}",
        "",
        "| Group | Qs | Strict P | Strict R | Article P | Article R | Correct | Faithful"
        " | Latency (s) | Tokens in/out | Cost ($) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    groups = [*summary.by_category.items(), ("**overall**", summary.overall)]
    for name, s in groups:
        lines.append(
            f"| {name} | {s.questions} | {_fmt(s.strict_precision)} | {_fmt(s.strict_recall)}"
            f" | {_fmt(s.article_precision)} | {_fmt(s.article_recall)} | {_fmt(s.correctness)}"
            f" | {_fmt(s.faithfulness)} | {s.mean_latency_s:.2f}"
            f" | {s.input_tokens}/{s.output_tokens} | {s.cost_usd:.4f} |"
        )
    return "\n".join(lines) + "\n"
