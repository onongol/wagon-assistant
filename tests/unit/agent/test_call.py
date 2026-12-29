import asyncio
import itertools

import httpx
import pytest
from google.genai.errors import ClientError
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_google_genai.chat_models import GoogleRateLimitError
from ollama import ResponseError

from app.agent.build import open_agent
from app.agent.call import ask, current_turn
from app.agent.errors import (
    AgentFailed,
    AgentTimeout,
    ModelUnavailable,
    StepLimitExceeded,
)


def exchange(question, answer, call_id):
    return [
        HumanMessage(question),
        AIMessage(
            "",
            tool_calls=[{"name": "search_docs", "args": {"query": "q"}, "id": call_id}],
        ),
        ToolMessage("текст", tool_call_id=call_id, name="search_docs"),
        AIMessage(answer),
    ]


def test_first_turn_is_everything_after_question():
    messages = exchange("Какая толщина гребня?", "Не менее 24 мм", "1")
    assert current_turn(messages) == messages[1:]


def test_earlier_turns_are_skipped():
    first = exchange("Какая толщина гребня?", "Не менее 24 мм", "1")
    second = exchange("А под погрузку?", "Не менее 25 мм", "2")
    assert current_turn(first + second) == second[1:]


class LoopingModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


class HangingModel(LoopingModel):
    async def _agenerate(self, *args, **kwargs):
        await asyncio.sleep(3600)


class FailingModel(LoopingModel):
    error: Exception

    async def _agenerate(self, *args, **kwargs):
        raise self.error


def endless_searches():
    for n in itertools.count():
        yield AIMessage(
            "",
            tool_calls=[
                {"name": "search_docs", "args": {"query": "тест"}, "id": f"call-{n}"}
            ],
        )


def assert_ask_raises(model, error, time_limit=60):
    async def run():
        async with open_agent(model) as agent:
            with pytest.raises(error) as raised:
                await ask(
                    agent,
                    "тест",
                    {"configurable": {"thread_id": "1"}},
                    time_limit=time_limit,
                )
            return raised.value

    return asyncio.run(run())


def test_endless_tool_calls_stop_at_step_limit():
    error = assert_ask_raises(
        LoopingModel(messages=endless_searches()), StepLimitExceeded
    )
    assert isinstance(error.messages[0], AIMessage)
    assert len(error.messages) > 1
    assert error.seconds > 0


def test_hanging_model_is_cut_off_by_timeout():
    error = assert_ask_raises(
        HangingModel(messages=iter([])), AgentTimeout, time_limit=0.1
    )
    [call] = error.model_calls
    assert call.seconds > 0
    assert (call.input_tokens, call.output_tokens, call.has_tool_calls) == (
        None,
        None,
        None,
    )


def test_every_model_call_is_recorded_in_order():
    usage = {"input_tokens": 100, "output_tokens": 10, "total_tokens": 110}
    search = next(endless_searches()).model_copy(update={"usage_metadata": usage})
    model = LoopingModel(messages=iter([search, AIMessage("ответ")]))

    async def run():
        async with open_agent(model) as agent:
            config = {"configurable": {"thread_id": "1"}}
            return await ask(agent, "тест", config, time_limit=60)

    calls = asyncio.run(run()).model_calls
    assert [(c.input_tokens, c.output_tokens, c.has_tool_calls) for c in calls] == [
        (100, 10, True),
        (None, None, False),
    ]


def gemini_rate_limit():
    error = GoogleRateLimitError("quota exceeded")
    error.__cause__ = ClientError(429, {"error": {"message": "quota exceeded"}})
    return error


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (ConnectionError("Failed to connect to Ollama"), ModelUnavailable),
        (httpx.ReadError("connection reset"), ModelUnavailable),
        (httpx.RemoteProtocolError("peer closed"), ModelUnavailable),
        (ResponseError("too many requests", 429), ModelUnavailable),
        (ResponseError("overloaded", 503), ModelUnavailable),
        (gemini_rate_limit(), ModelUnavailable),
        (ResponseError("model not found", 404), AgentFailed),
        (KeyError("bug"), AgentFailed),
    ],
)
def test_model_error_becomes_agent_error(error, expected):
    raised = assert_ask_raises(FailingModel(messages=iter([]), error=error), expected)
    assert raised.__cause__ is error
    assert len(raised.model_calls) == 1


def test_unexpected_error_is_logged_with_traceback(caplog):
    error = KeyError("bug")
    assert_ask_raises(FailingModel(messages=iter([]), error=error), AgentFailed)
    [record] = [r for r in caplog.records if r.name == "app.agent.errors"]
    assert record.levelname == "ERROR"
    assert record.exc_info[1] is error
