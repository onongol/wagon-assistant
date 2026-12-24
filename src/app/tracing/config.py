from pydantic import SecretStr
from pydantic_settings import BaseSettings

from app.settings_sources import settings_config


class LangfuseSettings(BaseSettings):
    model_config = settings_config("LANGFUSE_")

    public_key: str | None = None
    secret_key: SecretStr | None = None
    base_url: str = "https://cloud.langfuse.com"


def get_langfuse_settings() -> LangfuseSettings:
    return LangfuseSettings()
