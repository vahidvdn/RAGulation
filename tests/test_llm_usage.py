"""Token and cost tracking in `ragulation.llm`, with a fake chat model (no network)."""

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from ragulation.llm import UsageCallback, cost_usd, track_usage


def _fake_model(model_name: str, input_tokens: int, output_tokens: int) -> GenericFakeChatModel:
    reply = AIMessage(
        content="ok",
        usage_metadata={
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        },
        response_metadata={"model_name": model_name},
    )
    return GenericFakeChatModel(messages=iter([reply] * 5), callbacks=[UsageCallback()])


def test_cost_uses_the_price_table() -> None:
    # Haiku 5.5: $0.10 per million input tokens, $0.50 per million output tokens.
    assert cost_usd("claude-haiku-5-5", 1_000_000, 1_000_000) == pytest.approx(0.60)
    # A "provider:model" string works too.
    assert cost_usd("anthropic:claude-opus-5-5", 500_000, 0) == pytest.approx(2.00)
    assert cost_usd("openai:gpt-6.2-sol", 1_000_000, 1_000_000) == pytest.approx(12.00)


def test_unknown_models_cost_nothing() -> None:
    assert cost_usd("someone:unknown-model", 1_000, 1_000) == 0.0


def test_track_usage_sums_calls_per_model() -> None:
    opus = _fake_model("claude-opus-5-5", 1_000, 100)
    haiku = _fake_model("claude-haiku-5-5", 2_000, 200)
    with track_usage() as tracker:
        opus.invoke("hi")
        opus.invoke("hi again")
        haiku.invoke("hi")
    assert tracker.input_tokens == 4_000
    assert tracker.output_tokens == 400
    # Opus: 2,000 in x $4/M + 200 out x $20/M = $0.012; Haiku: $0.0002 + $0.0001.
    assert tracker.cost_usd == pytest.approx(0.0123)


def test_calls_outside_track_usage_are_not_counted() -> None:
    model = _fake_model("claude-opus-5-5", 1_000, 100)
    model.invoke("before")
    with track_usage() as tracker:
        pass
    assert tracker.input_tokens == 0
