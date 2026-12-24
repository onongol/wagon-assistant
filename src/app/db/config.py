from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings

from app.settings_sources import settings_config


class DatabaseSettings(BaseSettings):
    model_config = settings_config("POSTGRES_")

    host: str = "localhost"
    port: int = Field(default=5433, ge=1, le=65535)
    user: str = "wagon_assistant"
    password: SecretStr
    db: str = "wagon_assistant_db"


def get_database_settings() -> DatabaseSettings:
    return DatabaseSettings()
