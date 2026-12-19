from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

type Provider = Literal["ollama", "gemini"]


def model_name(provider: Provider, model: str) -> str:
    return f"{provider}:{model}"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    llm_provider: Provider = "ollama"
    llm_model: str
    embedding_model: str

    llm_timeout: float = Field(default=180.0, gt=0)
    agent_timeout: float = Field(default=240.0, gt=0)

    google_api_key: SecretStr | None = None
    gemini_embedding_dimensions: int | None = Field(default=None, gt=0)

    ollama_base_url: str = "http://localhost:11434"
    ollama_num_ctx: int = Field(default=16384, gt=0)

    search_max_distance_docs: float | None = Field(
        default=None, ge=0, le=2, allow_inf_nan=False
    )


def get_settings() -> Settings:
    return Settings()
