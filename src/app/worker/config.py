from urllib.parse import quote

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings

from app.settings_sources import settings_config


class RedisSettings(BaseSettings):
    model_config = settings_config("REDIS_")

    host: str = "localhost"
    port: int = Field(default=6379, ge=1, le=65535)
    password: SecretStr
    db: int = Field(default=0, ge=0)

    @property
    def url(self) -> str:
        password = quote(self.password.get_secret_value(), safe="")
        return f"redis://:{password}@{self.host}:{self.port}/{self.db}"


def get_redis_settings() -> RedisSettings:
    return RedisSettings()
