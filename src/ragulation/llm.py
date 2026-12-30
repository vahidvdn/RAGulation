"""Provider-agnostic factories for chat models and embeddings, plus usage tracking.

Pipelines depend on these factories rather than on a provider SDK, so models
can be switched through configuration alone.

Every chat model made here reports its token usage to whichever
`UsageTracker` is active (see `track_usage`). That is how the eval harness
measures tokens and cost per question without pipelines doing anything.
"""

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.exceptions import (
    ModelAuthenticationError,
    ModelConnectionError,
    ModelError,
    ModelPermissionDeniedError,
)

from ragulation.config import Settings, get_settings

# USD per million (input, output) tokens, keyed by model name without the
# "provider:" prefix. Some models cost more for very long prompts (Haiku 5.5
# over 100K tokens, GPT-6 over 272K); we never send prompts that long, so the
# table keeps just the base price.
PRICES_PER_MILLION: dict[str, tuple[float, float]] = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
    # https://developers.openai.com/api/docs/pricing
    "gpt-6.3-astra": (8.00, 40.00),
    "gpt-6.2-sol": (2.00, 10.00),
    "gpt-6.1-terra": (1.00, 5.00),
    "gpt-6-luna": (0.10, 0.50),
}


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """What a call cost in USD. Models missing from the price table cost 0."""
    name = model.split(":")[-1]  # "anthropic:claude-opus-5-5" -> "claude-opus-5-5"
    input_price, output_price = PRICES_PER_MILLION.get(name, (0.0, 0.0))
    return (input_tokens * input_price + output_tokens * output_price) / 1_000_000


class UsageTracker:
    """Adds up tokens per model. Safe to update from several threads at once."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        # model name -> [input_tokens, output_tokens]
        self.by_model: dict[str, list[int]] = {}

    def add(self, model: str, input_tokens: int, output_tokens: int) -> None:
        # `with lock:` holds the lock for the block, so two threads can't
        # interleave their read-modify-write of the same counter.
        with self._lock:
            counts = self.by_model.setdefault(model, [0, 0])
            counts[0] += input_tokens
            counts[1] += output_tokens

    @property
    def input_tokens(self) -> int:
        return sum(counts[0] for counts in self.by_model.values())

    @property
    def output_tokens(self) -> int:
        return sum(counts[1] for counts in self.by_model.values())

    @property
    def cost_usd(self) -> float:
        return sum(cost_usd(model, i, o) for model, (i, o) in self.by_model.items())


# A ContextVar is a variable whose value is per-thread (and per async task),
# like Node's AsyncLocalStorage. `track_usage` sets it; the callback reads it.
_current_tracker: ContextVar[UsageTracker | None] = ContextVar("usage_tracker", default=None)


@contextmanager
def track_usage() -> Iterator[UsageTracker]:
    """Count every chat-model call made inside the `with` block.

        with track_usage() as tracker:
            pipeline.answer(question)
        tracker.cost_usd

    `@contextmanager` turns this generator into something usable with `with`:
    code before `yield` runs on entry, code after it (in `finally`) on exit.
    """
    tracker = UsageTracker()
    token = _current_tracker.set(tracker)
    try:
        yield tracker
    finally:
        _current_tracker.reset(token)


class UsageCallback(BaseCallbackHandler):
    """A LangChain callback that reports each call's usage to the active tracker."""

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        tracker = _current_tracker.get()
        if tracker is None:
            return
        for generations in response.generations:
            for generation in generations:
                message = getattr(generation, "message", None)
                usage = getattr(message, "usage_metadata", None)
                if message is None or not usage:
                    continue
                model = message.response_metadata.get("model_name", "unknown")
                tracker.add(model, usage["input_tokens"], usage["output_tokens"])


# --- Failed model calls -----------------------------------------------------------
# LangChain turns each provider's errors into its own `ModelError` subclasses, so
# these checks work for any provider, not only Anthropic.

_KEY_HINT = (
    "Set the key for your model's provider in .env (OPENAI_API_KEY or "
    "ANTHROPIC_API_KEY), then try again."
)


def is_credentials_error(error: BaseException) -> bool:
    """True when the API key is missing, empty or rejected.

    Every later call would fail the same way, so a long job should stop at once
    instead of recording the same failure for every question.
    """
    if isinstance(error, ModelAuthenticationError | ModelPermissionDeniedError):
        return True
    # An empty key never reaches the API: the HTTP client refuses to send the
    # header `Authorization: Bearer ` and it surfaces as a "connection" error.
    return isinstance(error, ModelConnectionError) and "Bearer" in _messages_in_chain(error)


def describe_model_error(error: BaseException) -> str | None:
    """Explain a failed model call in plain words, or None if `error` isn't one."""
    if is_credentials_error(error):
        return f"The model API did not accept the API key (missing, empty or wrong). {_KEY_HINT}"
    if isinstance(error, ModelConnectionError):
        return "Could not connect to the model API. Check your internet connection and try again."
    if isinstance(error, ModelError):
        return f"The model API returned an error: {error}"
    return None


def _messages_in_chain(error: BaseException) -> str:
    # `raise X from Y` stores Y on `X.__cause__`, like `new Error(msg, { cause })` in JS.
    messages = []
    current: BaseException | None = error
    while current is not None:
        messages.append(str(current))
        current = current.__cause__
    return " | ".join(messages)


def get_chat_model(model: str | None = None, **kwargs: Any) -> Any:
    """Return a LangChain chat model; defaults to `settings.chat_model`."""
    from langchain.chat_models import init_chat_model

    settings = get_settings()
    name = model or settings.chat_model
    try:
        return init_chat_model(name, callbacks=[UsageCallback()], **kwargs)
    except Exception as error:
        # OpenAI's client refuses to be created without a key, and raises its own
        # error class. Convert it, so callers see one error for "no API key".
        if "Missing credentials" in str(error):
            raise ModelAuthenticationError(f"No API key for {name}") from error
        raise


def get_worker_model(**kwargs: Any) -> Any:
    """Return the cheaper model used for bulk extraction and judging."""
    return get_chat_model(get_settings().worker_model, **kwargs)


def get_embeddings(settings: Settings | None = None) -> Any:
    """Return a LangChain embeddings model; defaults to `settings.embedding_model`."""
    from langchain.embeddings import init_embeddings

    settings = settings or get_settings()
    return init_embeddings(settings.embedding_model)
