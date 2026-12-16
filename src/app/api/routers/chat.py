import asyncio
import time
import uuid
from typing import Annotated

import httpx
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, status
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.runnables import Runnable, RunnableConfig
from langgraph.errors import GraphRecursionError
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, Field

from app.api.dependencies import (
    get_agent,
    get_callbacks,
    get_db_settings,
    get_judge,
    get_model_name,
)
from app.db.config import DatabaseSettings
from app.monitoring.current_turn import current_turn
from app.monitoring.db.save import save_answer
from app.monitoring.judge import Evaluation
from app.monitoring.judge_answer import judge_answer
from app.monitoring.to_answer import to_answer
from app.search.citations import cite
from app.search.sources import Source

AGENT_TIMEOUT = 240
STEP_LIMIT_EXCEEDED = "Не удалось найти ответ. Уточните вопрос."
AGENT_TIMED_OUT = "Ответ занял слишком много времени. Попробуйте ещё раз."
MODEL_UNAVAILABLE = "Модель сейчас недоступна. Попробуйте позже."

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
    background_tasks: BackgroundTasks,
    agent: Annotated[CompiledStateGraph, Depends(get_agent)],
    judge: Annotated[Runnable[str, Evaluation], Depends(get_judge)],
    db_settings: Annotated[DatabaseSettings, Depends(get_db_settings)],
    model_name: Annotated[str, Depends(get_model_name)],
    callbacks: Annotated[list[BaseCallbackHandler], Depends(get_callbacks)],
) -> ChatAnswer:
    config: RunnableConfig = {
        "configurable": {"thread_id": body.thread_id},
        "callbacks": callbacks,
        "metadata": {"langfuse_session_id": body.thread_id},
    }
    started = time.perf_counter()

    try:
        async with asyncio.timeout(AGENT_TIMEOUT):
            result = await agent.ainvoke(
                {"messages": [("user", body.question)]}, config
            )
    except GraphRecursionError as error:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=STEP_LIMIT_EXCEEDED,
        ) from error
    except TimeoutError as error:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT, detail=AGENT_TIMED_OUT
        ) from error
    except (ConnectionError, httpx.ConnectError, httpx.TimeoutException) as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=MODEL_UNAVAILABLE
        ) from error

    seconds = time.perf_counter() - started

    turn = current_turn(result["messages"])
    cited = cite(result["messages"], turn[-1].text)
    answer = to_answer(body.thread_id, body.question, turn, model_name, seconds, cited)
    await asyncio.to_thread(save_answer, db_settings, answer)
    background_tasks.add_task(judge_answer, judge, db_settings, answer, config)

    return ChatAnswer(
        answer_id=answer.id,
        thread_id=body.thread_id,
        question=body.question,
        answer=answer.answer,
        sources=cited.sources,
        unsupported_citations=cited.unsupported,
    )
