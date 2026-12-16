import asyncio
import itertools

import httpx
from fastapi import FastAPI
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from app.agent import open_agent
from app.api import dependencies
from app.api.routers import chat


class LoopingModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


class HangingModel(LoopingModel):
    async def _agenerate(self, *args, **kwargs):
        await asyncio.sleep(3600)


class UnreachableModel(LoopingModel):
    async def _agenerate(self, *args, **kwargs):
        raise httpx.ConnectError("All connection attempts failed")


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
