import pytest
from pydantic import ValidationError

from app.monitoring.config import JudgeSettings


def make_judge(**values):
    return JudgeSettings(_env_file=None, **values)


def test_judge_needs_model():
    with pytest.raises(ValidationError):
        make_judge()


def test_unknown_judge_provider_fails():
    with pytest.raises(ValidationError):
        make_judge(judge_provider="openai", judge_model="gpt")


def test_reads_judge_prefixed_env(monkeypatch):
    monkeypatch.setenv("JUDGE_PROVIDER", "gemini")
    monkeypatch.setenv("JUDGE_MODEL", "gemini-judge")
    monkeypatch.setenv("JUDGE_GOOGLE_API_KEY", "judge-key")
    judge = make_judge()
    assert (judge.judge_provider, judge.judge_model) == ("gemini", "gemini-judge")
    assert judge.judge_google_api_key.get_secret_value() == "judge-key"
