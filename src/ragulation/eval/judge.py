"""The Judge: an LLM that grades an answer's correctness and Faithfulness.

The Judge is `get_worker_model()` (the cheap model), never the model that
wrote the Gold set. It answers with Pydantic models, so its output is
validated like any other input instead of being parsed out of free text.

Unit tests swap in a fake with the same two methods (see `tests/eval/fakes.py`).
"""

from functools import cached_property
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field

from ragulation.llm import get_worker_model


class CorrectnessVerdict(BaseModel):
    verdict: Literal["wrong", "partial", "correct"] = Field(
        description="How well the answer matches the reference answer."
    )
    reason: str = Field(description="One sentence explaining the verdict.")

    @property
    def score(self) -> float:
        return {"wrong": 0.0, "partial": 0.5, "correct": 1.0}[self.verdict]


class Claim(BaseModel):
    claim: str = Field(description="One factual statement made in the answer.")
    supported: bool = Field(description="True if the cited text states or directly implies it.")


class FaithfulnessVerdict(BaseModel):
    claims: list[Claim]

    @property
    def score(self) -> float:
        """Share of claims the cited text supports. No claims at all scores 0."""
        if not self.claims:
            return 0.0
        return sum(claim.supported for claim in self.claims) / len(self.claims)


# A Protocol is a structural interface, like a TS `interface`: any class with
# these two methods counts as a Judge, without inheriting from anything.
class Judge(Protocol):
    def correctness(
        self, question: str, reference_answer: str, answer: str
    ) -> CorrectnessVerdict: ...

    def faithfulness(self, answer: str, cited_texts: dict[str, str]) -> FaithfulnessVerdict: ...


_CORRECTNESS_PROMPT = """\
You grade answers to questions about the EU AI Act and the GDPR.

Compare the ANSWER with the REFERENCE ANSWER. Judge only the substance:
wording, length and style don't matter.
- "correct": it gives the same conclusion and the reference's key conditions or exceptions.
- "partial": the conclusion is right but a key condition or exception is missing or wrong.
- "wrong": the conclusion is wrong, or the answer doesn't address the question.

QUESTION:
{question}

REFERENCE ANSWER:
{reference_answer}

ANSWER:
{answer}
"""

_FAITHFULNESS_PROMPT = """\
You check whether an answer about EU law is supported by the legal text it cites.

Split the ANSWER into its separate factual claims. For each claim, decide
whether the CITED TEXT states it or directly implies it. Use only the cited
text, not your own knowledge of the law. Ignore sentences that make no
factual claim, such as "Here is the answer".

ANSWER:
{answer}

CITED TEXT:
{cited_text}
"""


class LLMJudge:
    """The real Judge, backed by the worker model.

    The model is only built on first use (`cached_property` runs the method
    once and remembers the result), so a Run that needs no grading, like
    `abstain`, never touches the API.
    """

    @cached_property
    def _correctness(self) -> Any:
        # `method="json_schema"` uses the API's structured outputs. The default
        # ("function_calling") forces a tool call, which current Claude models reject.
        return get_worker_model(max_tokens=16_000).with_structured_output(
            CorrectnessVerdict, method="json_schema"
        )

    @cached_property
    def _faithfulness(self) -> Any:
        return get_worker_model(max_tokens=16_000).with_structured_output(
            FaithfulnessVerdict, method="json_schema"
        )

    def correctness(self, question: str, reference_answer: str, answer: str) -> CorrectnessVerdict:
        prompt = _CORRECTNESS_PROMPT.format(
            question=question, reference_answer=reference_answer, answer=answer
        )
        verdict: CorrectnessVerdict = self._correctness.invoke(prompt)
        return verdict

    def faithfulness(self, answer: str, cited_texts: dict[str, str]) -> FaithfulnessVerdict:
        cited_text = "\n\n".join(f"[{unit_id}]\n{text}" for unit_id, text in cited_texts.items())
        verdict: FaithfulnessVerdict = self._faithfulness.invoke(
            _FAITHFULNESS_PROMPT.format(answer=answer, cited_text=cited_text)
        )
        return verdict
