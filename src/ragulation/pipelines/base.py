"""The contract every RAG pipeline (classic, graph, agentic) implements.

The shared interface means pipelines can be compared fairly in the arena.
"""

from typing import Protocol, runtime_checkable

from pydantic import BaseModel, Field


class Citation(BaseModel):
    """A pointer to a regulation unit, e.g. `AIA.Art6.2` or `GDPR.Art4.1`."""

    unit_id: str
    quote: str | None = None


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0


class Answer(BaseModel):
    text: str
    citations: list[Citation] = Field(default_factory=list)
    abstained: bool = False
    usage: Usage = Field(default_factory=Usage)
    # Free-form, pipeline-specific steps (retrievals, graph hops, agent actions).
    trace: list[dict[str, object]] = Field(default_factory=list)


@runtime_checkable
class Pipeline(Protocol):
    name: str

    def answer(self, question: str) -> Answer: ...
