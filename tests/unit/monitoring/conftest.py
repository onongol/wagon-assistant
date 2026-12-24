import pytest

from app.monitoring.config import JudgeSettings


@pytest.fixture(autouse=True)
def clean_judge_env(monkeypatch):
    for name in JudgeSettings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
