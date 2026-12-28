import asyncio
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager

import httpx
from langchain_core.messages import BaseMessage
from langgraph.errors import GraphRecursionError

from app.agent.model_calls import ModelCall


class AgentError(Exception):
    """A turn without an answer; `ask` fills in what was done before the error."""

    message = ""
    stop_reason = ""
    messages: Sequence[BaseMessage] = ()
    model_calls: Sequence[ModelCall] = ()
    seconds: float = 0.0

    def __str__(self) -> str:
        return self.message


class AgentTimeout(AgentError):
    message = "Ответ занял слишком много времени. Попробуйте ещё раз."
    stop_reason = "timeout"


class ModelUnavailable(AgentError):
    message = "Модель сейчас недоступна. Попробуйте позже."
    stop_reason = "model_unavailable"


class StepLimitExceeded(AgentError):
    message = "Не удалось найти ответ. Уточните вопрос."
    stop_reason = "step_limit"


@asynccontextmanager
async def agent_errors(time_limit: float) -> AsyncIterator[None]:
    """Limit the body to `time_limit` seconds and raise `AgentError` subclasses.

    Only our own limit becomes `AgentTimeout`; any other `TimeoutError` (socket,
    MCP) means the model or a tool could not be reached.
    """
    try:
        async with asyncio.timeout(time_limit) as limit:
            yield
    except TimeoutError as error:
        if not limit.expired():
            raise ModelUnavailable from error
        raise AgentTimeout from error
    except (ConnectionError, httpx.ConnectError, httpx.TimeoutException) as error:
        raise ModelUnavailable from error
    except GraphRecursionError as error:
        raise StepLimitExceeded from error
