import asyncio

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.errors import GraphRecursionError

from app import chat_service
from app.agent import StepLimitExceeded
from app.chat_service import ChatService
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
                    artifact={
                        "structured_content": {"sources": [{"id": "a1b2c3", **SOURCE}]}
                    },
                ),
                AIMessage("Не менее 25 мм [a1b2c3]."),
            ]
        }


@pytest.fixture
def recorded(monkeypatch):
    calls = []

    def fake_record(db_settings, answer):
        calls.append((db_settings, answer))

    monkeypatch.setattr(chat_service, "record_answer", fake_record)
    return calls


def test_answer_is_cited_and_recorded(recorded):
    service = ChatService(FakeAgent(), DB_SETTINGS, "fake", Tracing(trace_id="trace-1"))

    reply = asyncio.run(service.answer(QUESTION, "t-1"))

    assert reply.cited.text == "Не менее 25 мм [ПР НК, стр. 12]."
    assert [s.model_dump() for s in reply.cited.sources] == [SOURCE]
    assert reply.cited.unsupported == []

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


def test_nothing_is_recorded_when_the_agent_fails(recorded):
    service = ChatService(FailingAgent(), DB_SETTINGS, "fake", Tracing())

    with pytest.raises(StepLimitExceeded):
        asyncio.run(service.answer(QUESTION, "t-1"))

    assert recorded == []
