"""Two built-in pipelines that test the harness itself, plus the registry.

- `oracle` answers every Gold question perfectly. If it doesn't score ~1.0,
  the metrics are wired wrong.
- `abstain` always declines. It must score 1.0 on Unanswerable questions and
  0 everywhere else.

Real pipelines (Phase 3 onward) are added to `PIPELINES` too.
"""

from collections.abc import Callable

from ragulation.eval.gold import GoldSet
from ragulation.pipelines import Answer, Citation, Pipeline


class OraclePipeline:
    name = "oracle"

    def __init__(self, gold: GoldSet) -> None:
        # Look up each question's Gold question by its text.
        self._by_question = {q.question: q for q in gold.questions}

    def answer(self, question: str) -> Answer:
        gold_question = self._by_question[question]
        if gold_question.category == "unanswerable":
            return Answer(text=gold_question.reference_answer, abstained=True)
        return Answer(
            text=gold_question.reference_answer,
            citations=[Citation(unit_id=unit_id) for unit_id in gold_question.expected_ids],
        )


class AbstainPipeline:
    name = "abstain"

    def answer(self, question: str) -> Answer:
        return Answer(text="I can't answer that from the Corpus.", abstained=True)


# Name -> a function that builds the pipeline. Each factory gets the Gold set,
# which only `oracle` needs; the others ignore it.
PIPELINES: dict[str, Callable[[GoldSet], Pipeline]] = {
    "oracle": OraclePipeline,
    "abstain": lambda gold: AbstainPipeline(),
}
