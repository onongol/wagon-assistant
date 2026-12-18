import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.api import dependencies
from app.api.dependencies import Tracing
from app.api.routers import chat

QUESTION = "Какая толщина гребня допускается?"
SOURCE = {"document": "ПР НК", "page": 12, "page_end": 12}
DB_SETTINGS = object()


class FakeAgent:
    def __init__(self):
        self.calls = []

    async def ainvoke(self, input, config):
        self.calls.append(input)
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
def agent():
    return FakeAgent()


@pytest.fixture
def recorded(monkeypatch):
    calls = []

    def fake_record(db_settings, answer):
        calls.append((db_settings, answer))

    monkeypatch.setattr(chat, "record_answer", fake_record)
    return calls


@pytest.fixture
def client(agent):
    app = FastAPI()
    app.include_router(chat.router)
    app.dependency_overrides |= {
        dependencies.get_agent: lambda: agent,
        dependencies.get_db_settings: lambda: DB_SETTINGS,
        dependencies.get_model_name: lambda: "fake",
        dependencies.get_tracing: lambda: Tracing(trace_id="trace-1"),
    }
    return TestClient(app)


def test_answer_has_schema_and_cited_sources(client, recorded):
    response = client.post("/chat", json={"question": QUESTION, "thread_id": "t-1"})

    assert response.status_code == 200
    body = response.json()
    assert body.keys() == chat.ChatAnswer.model_fields.keys()
    assert body["question"] == QUESTION
    assert body["thread_id"] == "t-1"
    assert body["answer"] == "Не менее 25 мм [ПР НК, стр. 12]."
    assert body["sources"] == [SOURCE]
    assert body["unsupported_citations"] == []

    [(db_settings, answer)] = recorded
    assert db_settings is DB_SETTINGS
    assert body["answer_id"] == str(answer.id)
    assert answer.trace_id == "trace-1"


def test_empty_question_is_rejected(client, agent, recorded):
    response = client.post("/chat", json={"question": ""})

    assert response.status_code == 422
    assert (agent.calls, recorded) == ([], [])
