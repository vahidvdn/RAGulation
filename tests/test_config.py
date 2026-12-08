import pytest

from ragulation.config import Settings


def test_defaults() -> None:
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.chat_model == "anthropic:claude-opus-5-5"
    assert s.qdrant_url.startswith("http")


def test_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAGULATION_CHAT_MODEL", "anthropic:claude-sonnet-5-5")
    monkeypatch.setenv("RAGULATION_AGENT_MAX_STEPS", "3")
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.chat_model == "anthropic:claude-sonnet-5-5"
    assert s.agent_max_steps == 3


def test_secret_is_masked() -> None:
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert "ragulation" not in str(s.neo4j_password)
