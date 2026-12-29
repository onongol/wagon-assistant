import asyncio
import logging
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager

from langchain_core.messages import BaseMessage
from langgraph.errors import GraphRecursionError

from app.agent.model_calls import ModelCall
from app.llm.errors import is_temporary

logger = logging.getLogger(__name__)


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


class AgentFailed(AgentError):
    message = "Произошла внутренняя ошибка."
    stop_reason = "error"


@asynccontextmanager
async def agent_errors(time_limit: float) -> AsyncIterator[None]:
    """Limit the body to `time_limit` seconds and raise `AgentError` subclasses.

    Only our own limit becomes `AgentTimeout`; any other `TimeoutError` (socket,
    MCP) means the model or a tool could not be reached. An error without a class of
    its own becomes `AgentFailed` and is logged here, since callers handle it.
    """
    try:
        async with asyncio.timeout(time_limit) as limit:
            yield
    except TimeoutError as error:
        if not limit.expired():
            raise ModelUnavailable from error
        raise AgentTimeout from error
    except GraphRecursionError as error:
        raise StepLimitExceeded from error
    except Exception as error:
        if is_temporary(error):
            logger.warning("The model is unavailable: %r", error)
            raise ModelUnavailable from error
        logger.exception("The agent turn failed")
        raise AgentFailed from error
