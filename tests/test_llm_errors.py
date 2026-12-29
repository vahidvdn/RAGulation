"""Turning failed model calls into plain-words messages."""

import pytest
from langchain_core.exceptions import (
    ModelAuthenticationError,
    ModelConnectionError,
    ModelRateLimitError,
)

from ragulation.llm import describe_model_error, get_chat_model, is_credentials_error


def _empty_key_error() -> ModelConnectionError:
    # What the Anthropic client raises when the API key is an empty string:
    # a "connection" error caused by an illegal `Bearer ` header.
    try:
        try:
            raise ValueError("Illegal header value b'Bearer '")
        except ValueError as cause:
            raise ModelConnectionError("Connection error.") from cause
    except ModelConnectionError as error:
        return error


def test_rejected_key_is_a_credentials_error() -> None:
    error = ModelAuthenticationError("invalid x-api-key")
    assert is_credentials_error(error)
    assert "API key" in (describe_model_error(error) or "")


def test_empty_key_is_a_credentials_error_not_a_network_problem() -> None:
    error = _empty_key_error()
    assert is_credentials_error(error)
    assert "API key" in (describe_model_error(error) or "")


def test_missing_openai_key_is_a_credentials_error(monkeypatch: pytest.MonkeyPatch) -> None:
    # OpenAI's client complains as soon as it is created, before any request.
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_ADMIN_KEY", raising=False)
    with pytest.raises(ModelAuthenticationError) as caught:
        get_chat_model("openai:gpt-6-luna")
    assert "OPENAI_API_KEY" in (describe_model_error(caught.value) or "")


def test_plain_connection_error_is_reported_as_a_network_problem() -> None:
    error = ModelConnectionError("Connection error.")
    assert not is_credentials_error(error)
    assert "connect" in (describe_model_error(error) or "")


def test_other_model_errors_are_described() -> None:
    error = ModelRateLimitError("too many requests")
    assert not is_credentials_error(error)
    assert "too many requests" in (describe_model_error(error) or "")


def test_non_model_errors_are_left_alone() -> None:
    error = ValueError("a bug in our code")
    assert not is_credentials_error(error)
    assert describe_model_error(error) is None
