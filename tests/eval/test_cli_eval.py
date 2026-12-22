"""`ragulation eval generate` / `run` guards, and a full Run with no LLM calls."""

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from typer.testing import CliRunner

from ragulation.cli import app
from ragulation.config import get_settings
from ragulation.eval.gold import GoldSet, corpus_hashes, gold_path, save_gold
from ragulation.ingest.corpus import load_corpus

PROCESSED = Path(__file__).parent.parent.parent / "data" / "processed"
runner = CliRunner()


@pytest.fixture
def evals_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Point the CLI at a temporary evals folder and the committed Corpus."""
    monkeypatch.setenv("RAGULATION_EVALS_DIR", str(tmp_path))
    monkeypatch.setenv("RAGULATION_DATA_DIR", str(PROCESSED.parent))
    get_settings.cache_clear()  # settings are cached; re-read the env vars
    yield tmp_path
    get_settings.cache_clear()


def _save(gold: GoldSet, evals_dir: Path, hashes: dict[str, str]) -> None:
    save_gold(gold.model_copy(update={"corpus_hashes": hashes}), gold_path(evals_dir))


def test_generate_refuses_to_overwrite_without_force(evals_dir: Path, gold: GoldSet) -> None:
    _save(gold, evals_dir, gold.corpus_hashes)
    before = gold_path(evals_dir).read_text()
    result = runner.invoke(app, ["eval", "generate"])
    assert result.exit_code == 1
    assert "--force" in result.output
    assert gold_path(evals_dir).read_text() == before


def test_run_refuses_a_gold_set_from_another_corpus(evals_dir: Path, gold: GoldSet) -> None:
    _save(gold, evals_dir, {"AIA": "old", "GDPR": "old"})
    result = runner.invoke(app, ["eval", "run", "--pipeline", "abstain"])
    assert result.exit_code == 1
    assert "different Corpus" in result.output


def test_run_rejects_an_unknown_pipeline(evals_dir: Path) -> None:
    result = runner.invoke(app, ["eval", "run", "--pipeline", "nope"])
    assert result.exit_code == 1
    assert "oracle" in result.output


def test_abstain_run_writes_json_and_markdown(evals_dir: Path, gold: GoldSet) -> None:
    _save(gold, evals_dir, corpus_hashes(load_corpus(PROCESSED)))
    result = runner.invoke(app, ["eval", "run", "--pipeline", "abstain"])
    assert result.exit_code == 0, result.output

    json_files = list((evals_dir / "results" / "abstain").glob("*.json"))
    assert len(json_files) == 1
    data = json.loads(json_files[0].read_text())
    assert data["summary"]["correct_abstention_rate"] == 1.0
    assert data["models"]["judge"] == get_settings().worker_model
    assert len(data["gold_sha256"]) == 64
    assert json_files[0].with_suffix(".md").exists()
