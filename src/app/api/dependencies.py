from dataclasses import dataclass, field
from typing import TypedDict

from fastapi import Request
from langchain_core.callbacks import BaseCallbackHandler
from langfuse import Langfuse
from langgraph.graph.state import CompiledStateGraph

from app.db.config import DatabaseSettings
from app.tracing.client import trace_callbacks


class State(TypedDict):
    agent: CompiledStateGraph
    db_settings: DatabaseSettings
    model_name: str
    langfuse_public_key: str | None


@dataclass(frozen=True)
class Tracing:
    trace_id: str | None = None
    callbacks: list[BaseCallbackHandler] = field(default_factory=list)


def get_agent(request: Request) -> CompiledStateGraph:
    return request.state.agent


def get_db_settings(request: Request) -> DatabaseSettings:
    return request.state.db_settings


def get_model_name(request: Request) -> str:
    return request.state.model_name


def get_tracing(request: Request) -> Tracing:
    public_key = request.state.langfuse_public_key
    if public_key is None:
        return Tracing()
    trace_id = Langfuse.create_trace_id()
    return Tracing(trace_id=trace_id, callbacks=trace_callbacks(public_key, trace_id))
