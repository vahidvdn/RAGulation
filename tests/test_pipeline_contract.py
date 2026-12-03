from ragulation.pipelines import Answer, Citation, Pipeline


class EchoPipeline:
    name = "echo"

    def answer(self, question: str) -> Answer:
        return Answer(text=question, citations=[Citation(unit_id="AIA.Art3.4")])


def test_dummy_pipeline_satisfies_protocol() -> None:
    pipe = EchoPipeline()
    assert isinstance(pipe, Pipeline)
    result = pipe.answer("What is a deployer?")
    assert result.citations[0].unit_id == "AIA.Art3.4"
    assert result.abstained is False
    assert result.usage.input_tokens == 0
