from pydantic_settings import BaseSettings, SettingsConfigDict

from app.config import Provider


class JudgeSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="JUDGE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    provider: Provider
    model: str


def get_judge_settings() -> JudgeSettings:
    return JudgeSettings()
