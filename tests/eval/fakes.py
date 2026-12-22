"""Test doubles shared by the eval tests."""

from ragulation.eval.judge import Claim, CorrectnessVerdict, FaithfulnessVerdict


class FakeJudge:
    """Always says "correct" and "every claim supported", and counts its calls."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def correctness(self, question: str, reference_answer: str, answer: str) -> CorrectnessVerdict:
        self.calls.append(f"correctness:{question}")
        return CorrectnessVerdict(verdict="correct", reason="matches")

    def faithfulness(self, answer: str, cited_texts: dict[str, str]) -> FaithfulnessVerdict:
        self.calls.append(f"faithfulness:{answer}")
        return FaithfulnessVerdict(claims=[Claim(claim=answer, supported=True)])
