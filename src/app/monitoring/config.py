from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings

from app.llm.config import Provider
from app.settings_sources import settings_config


class JudgeSettings(BaseSettings):
    model_config = settings_config()

    judge_provider: Provider = "ollama"
    judge_model: str
    judge_timeout: float = Field(default=180.0, gt=0)

    judge_google_api_key: SecretStr | None = None

    judge_ollama_base_url: str = "http://localhost:11434"
    judge_ollama_num_ctx: int = Field(default=16384, gt=0)
    judge_ollama_thinking: bool = False


def get_judge_settings() -> JudgeSettings:
    return JudgeSettings()
