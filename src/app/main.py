import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from pydantic import BaseModel, Field

from app.agent import open_agent
from app.config import get_settings
from app.llm import get_chat_model


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    thread_id: str = Field(
        default_factory=lambda: uuid.uuid4().hex, min_length=1, max_length=100
    )


class ChatAnswer(BaseModel):
    thread_id: str
    question: str
    answer: str


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    async with open_agent(get_chat_model(get_settings())) as agent:
        app.state.agent = agent
        yield


app = FastAPI(title="Wagon assistant", lifespan=lifespan)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/chat")
async def chat(body: ChatRequest, request: Request) -> ChatAnswer:
    result = await request.app.state.agent.ainvoke(
        {"messages": [("user", body.question)]},
        {"configurable": {"thread_id": body.thread_id}},
    )

    return ChatAnswer(
        thread_id=body.thread_id,
        question=body.question,
        answer=result["messages"][-1].text,
    )
