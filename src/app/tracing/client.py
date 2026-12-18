from dataclasses import dataclass, field

from langchain_core.callbacks import BaseCallbackHandler
from langfuse import Langfuse
from langfuse.langchain import CallbackHandler

from app.tracing.config import LangfuseSettings


@dataclass(frozen=True)
class Tracing:
    trace_id: str | None = None
    callbacks: list[BaseCallbackHandler] = field(default_factory=list)


def get_langfuse(settings: LangfuseSettings) -> Langfuse | None:
    if not (settings.public_key and settings.secret_key):
        return None
    return Langfuse(
        public_key=settings.public_key,
        secret_key=settings.secret_key.get_secret_value(),
        base_url=settings.base_url,
    )


def trace_callbacks(public_key: str, trace_id: str) -> list[BaseCallbackHandler]:
    return [
        CallbackHandler(public_key=public_key, trace_context={"trace_id": trace_id})
    ]
