import asyncio
import itertools

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.agent import open_agent
from app.api import dependencies
from app.api.routers import chat

QUESTION = "Какая толщина гребня допускается?"
SOURCE = {"document": "ПР НК", "page": 12, "page_end": 12}
JUDGE = object()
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
def saved(monkeypatch):
    calls = []

    def fake_save(db_settings, answer):
        calls.append((db_settings, answer))

    monkeypatch.setattr(chat, "save_answer", fake_save)
    return calls


@pytest.fixture
def judged(monkeypatch):
    calls = []

    def fake_judge(judge, db_settings, answer, config):
        calls.append((judge, db_settings, answer))

    monkeypatch.setattr(chat, "judge_answer", fake_judge)
    return calls


@pytest.fixture
def client(agent):
    app = FastAPI()
    app.include_router(chat.router)
    app.dependency_overrides |= {
        dependencies.get_agent: lambda: agent,
        dependencies.get_judge: lambda: JUDGE,
        dependencies.get_db_settings: lambda: DB_SETTINGS,
        dependencies.get_model_name: lambda: "fake",
        dependencies.get_callbacks: lambda: [],
    }
    return TestClient(app)


def test_answer_has_schema_and_cited_sources(client, saved, judged):
    response = client.post("/chat", json={"question": QUESTION, "thread_id": "t-1"})

    assert response.status_code == 200
    body = response.json()
    assert body.keys() == chat.ChatAnswer.model_fields.keys()
    assert body["question"] == QUESTION
    assert body["thread_id"] == "t-1"
    assert body["answer"] == "Не менее 25 мм [ПР НК, стр. 12]."
    assert body["sources"] == [SOURCE]
    assert body["unsupported_citations"] == []

    [(db_settings, answer)] = saved
    assert db_settings is DB_SETTINGS
    assert body["answer_id"] == str(answer.id)
    assert judged == [(JUDGE, DB_SETTINGS, answer)]


def test_empty_question_is_rejected(client, agent, saved, judged):
    response = client.post("/chat", json={"question": ""})

    assert response.status_code == 422
    assert (agent.calls, saved, judged) == ([], [], [])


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


async def post_chat(model):
    async with open_agent(model) as agent:
        app = FastAPI()
        app.include_router(chat.router)
        app.dependency_overrides |= {
            dependencies.get_agent: lambda: agent,
            dependencies.get_judge: lambda: None,
            dependencies.get_db_settings: lambda: None,
            dependencies.get_model_name: lambda: "fake",
            dependencies.get_callbacks: lambda: [],
        }
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            return await client.post("/chat", json={"question": "тест"})


def test_endless_tool_calls_stop_at_step_limit():
    response = asyncio.run(post_chat(LoopingModel(messages=endless_searches())))

    assert response.status_code == 500
    assert response.json() == {"detail": chat.STEP_LIMIT_EXCEEDED}


def test_hanging_model_is_cut_off_by_timeout(monkeypatch):
    monkeypatch.setattr(chat, "AGENT_TIMEOUT", 0.1)

    response = asyncio.run(post_chat(HangingModel(messages=iter([]))))

    assert response.status_code == 504
    assert response.json() == {"detail": chat.AGENT_TIMED_OUT}


def test_unreachable_model_is_unavailable():
    response = asyncio.run(post_chat(UnreachableModel(messages=iter([]))))

    assert response.status_code == 503
    assert response.json() == {"detail": chat.MODEL_UNAVAILABLE}
