"""Provider-agnostic factories for chat models and embeddings.

Pipelines depend on these factories rather than on a provider SDK, so models
can be switched through configuration alone.
"""

from typing import Any

from ragulation.config import Settings, get_settings


def get_chat_model(model: str | None = None, **kwargs: Any) -> Any:
    """Return a LangChain chat model; defaults to `settings.chat_model`."""
    from langchain.chat_models import init_chat_model

    settings = get_settings()
    return init_chat_model(model or settings.chat_model, **kwargs)


def get_worker_model(**kwargs: Any) -> Any:
    """Return the cheaper model used for bulk extraction and judging."""
    return get_chat_model(get_settings().worker_model, **kwargs)


def get_embeddings(settings: Settings | None = None) -> Any:
    """Return a LangChain embeddings model; defaults to `settings.embedding_model`."""
    from langchain.embeddings import init_embeddings

    settings = settings or get_settings()
    return init_embeddings(settings.embedding_model)
