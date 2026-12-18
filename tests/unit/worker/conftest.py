import pytest


@pytest.fixture(autouse=True)
def redis_password(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REDIS_PASSWORD", "test")
