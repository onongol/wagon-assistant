import pytest

from app.tracing.config import LangfuseSettings


@pytest.fixture(autouse=True)
def clean_langfuse_env(monkeypatch):
    for name in LangfuseSettings.model_fields:
        monkeypatch.delenv(f"LANGFUSE_{name.upper()}", raising=False)
