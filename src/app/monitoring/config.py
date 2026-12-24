from pydantic_settings import BaseSettings

from app.config import Provider
from app.settings_sources import settings_config


class JudgeSettings(BaseSettings):
    model_config = settings_config("JUDGE_")

    provider: Provider
    model: str


def get_judge_settings() -> JudgeSettings:
    return JudgeSettings()
