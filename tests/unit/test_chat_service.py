import asyncio
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_mcp_adapters.tools import MCPToolArtifact
from langgraph.errors import GraphRecursionError

from app import chat_service
from app.agent import StepLimitExceeded
from app.chat_service import ChatService
from app.search.docs_tool import FoundSource, structured_content
from app.tracing.client import Tracing

QUESTION = "Какая толщина гребня допускается?"
SOURCE = {"document": "ПР НК", "page": 12, "page_end": 12}
DB_SETTINGS = object()


class FakeAgent:
    async def ainvoke(self, input, config):
        return {
            "messages": [
                HumanMessage(QUESTION),
                AIMessage(
                    "",
                    tool_calls=[
                        {
                            "name": "search_docs",
                            "args": {"query": "толщина гребня"},
                            "id": "call-1",
                        }
                    ],
                ),
                ToolMessage(
                    "[a1b2c3] ПР НК, стр. 12\nТолщина гребня не менее 25 мм.",
                    name="search_docs",
                    tool_call_id="call-1",
                    artifact=MCPToolArtifact(
                        structured_content=structured_content(
                            [FoundSource(id="a1b2c3", **SOURCE)]
                        )
                    ),
                ),
                AIMessage("Не менее 25 мм [a1b2c3]."),
            ]
        }


def make_service(agent, tracing):
    return ChatService(
        agent=agent,
        db_settings=DB_SETTINGS,
        model_name="fake",
        agent_timeout=60,
        tracing=tracing,
    )


@pytest.fixture
def recorded(monkeypatch):
    calls = []

    def fake_record(db_settings, answer):
        calls.append((db_settings, answer))

    monkeypatch.setattr(chat_service, "record_answer", fake_record)
    return calls


def test_answer_is_cited_and_recorded(recorded):
    service = make_service(FakeAgent(), Tracing(trace_id="trace-1"))

    reply = asyncio.run(service.answer(QUESTION, "t-1"))

    assert reply.cited.text == "Не менее 25 мм [ПР НК, стр. 12]."
    assert [s.model_dump() for s in reply.cited.sources] == [SOURCE]
    assert reply.cited.unsupported == ()

    [(db_settings, answer)] = recorded
    assert db_settings is DB_SETTINGS
    assert reply.answer_id == answer.id
    assert (answer.thread_id, answer.model, answer.trace_id) == (
        "t-1",
        "fake",
        "trace-1",
    )


class FailingAgent:
    async def ainvoke(self, input, config):
        raise GraphRecursionError

    async def aget_state(self, config):
        messages = (await FakeAgent().ainvoke({}, config))["messages"]
        return SimpleNamespace(values={"messages": messages[:-1]})


def test_failed_turn_is_recorded_without_an_answer(recorded):
    service = make_service(FailingAgent(), Tracing())

    with pytest.raises(StepLimitExceeded):
        asyncio.run(service.answer(QUESTION, "t-1"))

    [(_, answer)] = recorded
    assert (
        answer.answer,
        answer.stop_reason,
        answer.model_calls,
        answer.search_calls,
    ) == (None, "step_limit", 1, 1)


def test_agent_error_survives_a_failed_record(monkeypatch):
    def db_down(db_settings, answer):
        raise OSError("Postgres is down")

    monkeypatch.setattr(chat_service, "record_answer", db_down)
    service = make_service(FailingAgent(), Tracing())

    with pytest.raises(StepLimitExceeded):
        asyncio.run(service.answer(QUESTION, "t-1"))
