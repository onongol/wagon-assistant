from collections.abc import Callable

import pytest

from app.config import Settings


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)


@pytest.fixture
def make_settings() -> Callable[..., Settings]:
    def make(**overrides: object) -> Settings:
        values = {"llm_model": "chat-model", "embedding_model": "embedding-model"}
        return Settings(_env_file=None, **(values | overrides))

    return make
