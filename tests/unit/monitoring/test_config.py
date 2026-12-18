import pytest
from pydantic import ValidationError

from app.monitoring.config import JudgeSettings


def make_judge(**values):
    return JudgeSettings(_env_file=None, **values)


@pytest.mark.parametrize(
    "values", [{}, {"provider": "ollama"}, {"model": "judge"}], ids=str
)
def test_judge_needs_provider_and_model(values):
    with pytest.raises(ValidationError):
        make_judge(**values)


def test_unknown_judge_provider_fails():
    with pytest.raises(ValidationError):
        make_judge(provider="openai", model="gpt")


def test_reads_judge_prefixed_env(monkeypatch):
    monkeypatch.setenv("JUDGE_PROVIDER", "gemini")
    monkeypatch.setenv("JUDGE_MODEL", "gemini-judge")
    judge = make_judge()
    assert (judge.provider, judge.model) == ("gemini", "gemini-judge")
