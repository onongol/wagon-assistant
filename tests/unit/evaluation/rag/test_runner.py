import asyncio

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from ollama import ResponseError

from app.agent import open_agent
from app.evaluation.questions import NoAnswerQuestion
from app.evaluation.rag.runner import evaluate_one


class FailingModel(GenericFakeChatModel):
    error: Exception

    def bind_tools(self, tools, **kwargs):
        return self

    async def _agenerate(self, *args, **kwargs):
        raise self.error


def test_agent_error_row_names_the_cause():
    model = FailingModel(messages=iter([]), error=ResponseError("model not found", 404))
    question = NoAnswerQuestion(question="тест", kind="no_answer")

    async def run():
        async with open_agent(model) as agent:
            return await evaluate_one(agent, None, question, "1", time_limit=60)

    row = asyncio.run(run())
    assert row.error == (
        "AgentFailed: ResponseError: model not found (status code: 404)"
    )
