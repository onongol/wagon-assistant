import time
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import LLMResult


@dataclass(frozen=True)
class ModelCall:
    """One call of the model; only `seconds` is known if it did not finish."""

    seconds: float
    input_tokens: int | None = None
    output_tokens: int | None = None
    has_tool_calls: bool | None = None


class ModelCallRecorder(AsyncCallbackHandler):
    def __init__(self) -> None:
        self._started: dict[UUID, float] = {}
        self._ended: dict[UUID, ModelCall] = {}

    async def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        self._started[run_id] = time.perf_counter()

    async def on_llm_end(
        self, response: LLMResult, *, run_id: UUID, **kwargs: Any
    ) -> None:
        message = getattr(response.generations[0][0], "message", None)
        if not isinstance(message, AIMessage):
            message = AIMessage("")
        usage = message.usage_metadata
        self._ended[run_id] = ModelCall(
            seconds=self._seconds(run_id),
            input_tokens=usage["input_tokens"] if usage else None,
            output_tokens=usage["output_tokens"] if usage else None,
            has_tool_calls=bool(message.tool_calls),
        )

    async def on_llm_error(
        self, error: BaseException, *, run_id: UUID, **kwargs: Any
    ) -> None:
        self._ended[run_id] = ModelCall(seconds=self._seconds(run_id))

    def calls(self) -> tuple[ModelCall, ...]:
        """Return the calls in order; one cut off by a timeout lasts until now."""
        return tuple(
            self._ended.get(run_id) or ModelCall(seconds=self._seconds(run_id))
            for run_id in self._started
        )

    def _seconds(self, run_id: UUID) -> float:
        return time.perf_counter() - self._started[run_id]
