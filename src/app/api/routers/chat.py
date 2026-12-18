import asyncio
import uuid
from typing import Annotated

from fastapi import APIRouter, Depends
from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, Field

from app.agent import ask
from app.api.dependencies import (
    Tracing,
    get_agent,
    get_db_settings,
    get_model_name,
    get_tracing,
)
from app.db.config import DatabaseSettings
from app.monitoring.record import record_answer
from app.monitoring.to_answer import to_answer
from app.search.sources import Source

router = APIRouter()


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    thread_id: str = Field(
        default_factory=lambda: uuid.uuid4().hex, min_length=1, max_length=100
    )


class ChatAnswer(BaseModel):
    answer_id: uuid.UUID
    thread_id: str
    question: str
    answer: str
    sources: list[Source]
    unsupported_citations: list[str]


@router.post("/chat")
async def chat(
    body: ChatRequest,
    agent: Annotated[CompiledStateGraph, Depends(get_agent)],
    db_settings: Annotated[DatabaseSettings, Depends(get_db_settings)],
    model_name: Annotated[str, Depends(get_model_name)],
    tracing: Annotated[Tracing, Depends(get_tracing)],
) -> ChatAnswer:
    config: RunnableConfig = {
        "configurable": {"thread_id": body.thread_id},
        "callbacks": tracing.callbacks,
        "metadata": {"langfuse_session_id": body.thread_id},
    }
    turn = await ask(agent, body.question, config)

    answer = to_answer(
        body.thread_id,
        body.question,
        turn.turn,
        model_name,
        turn.seconds,
        turn.cited,
        tracing.trace_id,
    )

    await asyncio.to_thread(record_answer, db_settings, answer)

    return ChatAnswer(
        answer_id=answer.id,
        thread_id=body.thread_id,
        question=body.question,
        answer=answer.answer,
        sources=turn.cited.sources,
        unsupported_citations=turn.cited.unsupported,
    )
