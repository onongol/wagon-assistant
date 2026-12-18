import logging
from dataclasses import dataclass
from typing import Self

from langchain_core.runnables import RunnableConfig
from langfuse import Langfuse

from app.tracing.client import get_langfuse, trace_callbacks
from app.tracing.config import LangfuseSettings

logger = logging.getLogger(__name__)


def judge_trace_id(answer_id: str) -> str:
    return Langfuse.create_trace_id(seed=f"{answer_id}-judge")


@dataclass(frozen=True)
class JudgeTracer:
    langfuse: Langfuse | None = None
    public_key: str | None = None

    @classmethod
    def from_settings(cls, settings: LangfuseSettings) -> Self:
        langfuse = get_langfuse(settings)
        if langfuse is None:
            return cls()
        return cls(langfuse, settings.public_key)

    def config(self, answer_id: str, thread_id: str) -> RunnableConfig:
        if self.langfuse is None or self.public_key is None:
            return {}
        return {
            "callbacks": trace_callbacks(self.public_key, judge_trace_id(answer_id)),
            "metadata": {"langfuse_session_id": thread_id, "answer_id": answer_id},
        }

    def score(
        self,
        trace_id: str | None,
        answer_id: str,
        relevance: str,
        explanation: str,
        judge_model: str,
    ) -> None:
        if self.langfuse is None or trace_id is None:
            return
        try:
            self.langfuse.create_score(
                name="relevance",
                value=relevance,
                trace_id=trace_id,
                score_id=f"{answer_id}-relevance",
                data_type="CATEGORICAL",
                comment=explanation,
                metadata={
                    "judge_model": judge_model,
                    "judge_trace_id": judge_trace_id(answer_id),
                },
            )
        except Exception:
            logger.exception("Langfuse score failed for answer %s", answer_id)

    def flush(self) -> None:
        if self.langfuse is None:
            return
        try:
            self.langfuse.flush()
        except Exception:
            logger.exception("Langfuse flush failed")
