from collections.abc import Callable

import pytest

from app.llm.config import Settings
from app.tracing import client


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


@pytest.fixture
def handlers(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, object]]:
    calls = []

    def fake_handler(**kwargs: object) -> str:
        calls.append(kwargs)
        return "handler"

    monkeypatch.setattr(client, "CallbackHandler", fake_handler)
    return calls
