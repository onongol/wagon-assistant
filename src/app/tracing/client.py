from langfuse import Langfuse

from app.tracing.config import LangfuseSettings


def get_langfuse(settings: LangfuseSettings) -> Langfuse | None:
    if not (settings.public_key and settings.secret_key):
        return None
    return Langfuse(
        public_key=settings.public_key,
        secret_key=settings.secret_key.get_secret_value(),
        base_url=settings.base_url,
    )
