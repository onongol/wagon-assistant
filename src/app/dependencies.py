from typing import TypedDict

from fastapi import Request
from langchain_core.runnables import Runnable
from langgraph.graph.state import CompiledStateGraph

from app.db.config import DatabaseSettings
from app.monitoring.judge import Evaluation


class State(TypedDict):
    agent: CompiledStateGraph
    judge: Runnable[str, Evaluation]
    db_settings: DatabaseSettings
    model_name: str


def get_agent(request: Request) -> CompiledStateGraph:
    return request.state.agent


def get_judge(request: Request) -> Runnable[str, Evaluation]:
    return request.state.judge


def get_db_settings(request: Request) -> DatabaseSettings:
    return request.state.db_settings


def get_model_name(request: Request) -> str:
    return request.state.model_name
