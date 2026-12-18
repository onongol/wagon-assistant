from typing import Annotated, TypedDict

from fastapi import Depends, Request
from langfuse import Langfuse
from langgraph.graph.state import CompiledStateGraph

from app.chat_service import ChatService
from app.db.config import DatabaseSettings
from app.tracing.client import Tracing, trace_callbacks


class State(TypedDict):
    agent: CompiledStateGraph
    db_settings: DatabaseSettings
    model_name: str
    agent_timeout: float
    langfuse_public_key: str | None


def get_db_settings(request: Request) -> DatabaseSettings:
    return request.state.db_settings


def get_tracing(request: Request) -> Tracing:
    public_key = request.state.langfuse_public_key
    if public_key is None:
        return Tracing()
    trace_id = Langfuse.create_trace_id()
    return Tracing(trace_id=trace_id, callbacks=trace_callbacks(public_key, trace_id))


def get_chat_service(
    request: Request,
    db_settings: Annotated[DatabaseSettings, Depends(get_db_settings)],
    tracing: Annotated[Tracing, Depends(get_tracing)],
) -> ChatService:
    return ChatService(
        request.state.agent,
        db_settings,
        request.state.model_name,
        request.state.agent_timeout,
        tracing,
    )
