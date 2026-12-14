from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    llm_provider: Literal["ollama", "gemini"] = "ollama"
    llm_model: str
    embedding_model: str

    llm_timeout: float = Field(default=180.0, gt=0)
    structured_output: bool = False

    google_api_key: SecretStr | None = None
    gemini_embedding_dimensions: int | None = Field(default=None, gt=0)

    ollama_base_url: str = "http://localhost:11434"
    ollama_num_ctx: int = Field(default=16384, gt=0)

    search_max_distance_docs: float | None = Field(
        default=None, ge=0, le=2, allow_inf_nan=False
    )


def get_settings() -> Settings:
    return Settings()
