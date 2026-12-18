import asyncio
import itertools

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pydantic import Field

from app.agent import (
    SYSTEM_PROMPT,
    AgentTimeout,
    ModelUnavailable,
    StepLimitExceeded,
    ask,
    current_turn,
    open_agent,
)


class FakeModel(GenericFakeChatModel):
    tools: list[str] = Field(default_factory=list)
    prompts: list = Field(default_factory=list)

    def bind_tools(self, tools, **kwargs):
        self.tools = [tool.name for tool in tools]
        return self

    def _generate(self, messages, *args, **kwargs):
        self.prompts.append(messages)
        return super()._generate(messages, *args, **kwargs)


def run_turns(model, *turns):
    async def run():
        async with open_agent(model) as agent:
            for thread_id, text in turns:
                await agent.ainvoke(
                    {"messages": [("user", text)]},
                    {"configurable": {"thread_id": thread_id}},
                )

    asyncio.run(run())


def texts(messages):
    return [message.text for message in messages]


def test_model_gets_search_tool_and_system_prompt():
    model = FakeModel(messages=iter([AIMessage("ответ")]))
    run_turns(model, ("1", "вопрос"))
    assert model.tools == ["search_docs"]
    [prompt] = model.prompts
    assert texts(prompt) == [SYSTEM_PROMPT, "вопрос"]


def test_search_error_is_returned_to_the_model():
    # The server rejects an empty query before it needs the model or database.
    call = {"name": "search_docs", "args": {"query": ""}, "id": "call-1"}
    model = FakeModel(
        messages=iter([AIMessage("", tool_calls=[call]), AIMessage("ответ")])
    )
    run_turns(model, ("1", "вопрос"))
    result = model.prompts[1][-1]
    assert result.tool_call_id == "call-1"
    assert result.status == "error"
    assert "search_docs" in result.text


def test_history_is_kept_separately_for_each_thread():
    model = FakeModel(messages=iter([AIMessage(f"ответ {n}") for n in (1, 2, 3)]))
    run_turns(model, ("1", "первый"), ("2", "чужой"), ("1", "второй"))
    assert texts(model.prompts[1][1:]) == ["чужой"]
    assert texts(model.prompts[2][1:]) == ["первый", "ответ 1", "второй"]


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


class UnreachableModel(LoopingModel):
    async def _agenerate(self, *args, **kwargs):
        raise ConnectionError("Failed to connect to Ollama")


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
            with pytest.raises(error):
                await ask(
                    agent,
                    "тест",
                    {"configurable": {"thread_id": "1"}},
                    time_limit=time_limit,
                )

    asyncio.run(run())


def test_endless_tool_calls_stop_at_step_limit():
    assert_ask_raises(LoopingModel(messages=endless_searches()), StepLimitExceeded)


def test_hanging_model_is_cut_off_by_timeout():
    assert_ask_raises(HangingModel(messages=iter([])), AgentTimeout, time_limit=0.1)


def test_unreachable_model_is_unavailable():
    assert_ask_raises(UnreachableModel(messages=iter([])), ModelUnavailable)
