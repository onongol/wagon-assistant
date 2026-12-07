from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class DatabaseSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="POSTGRES_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    host: str = "localhost"
    port: int = Field(default=5433, ge=1, le=65535)
    user: str = "wagon_assistant"
    password: SecretStr
    db: str = "wagon_assistant_db"


def get_database_settings() -> DatabaseSettings:
    return DatabaseSettings()
