from unittest.mock import MagicMock

import pytest

from app.tracing import judge_trace
from app.tracing.config import LangfuseSettings
from app.tracing.judge_trace import JudgeTracer, judge_trace_id


@pytest.fixture
def langfuse():
    return MagicMock()


def score(tracer, trace_id="trace-1"):
    tracer.score(trace_id, "answer-1", "RELEVANT", "Отвечает.", "ollama:judge")


def test_judge_trace_id_is_stable_per_answer():
    assert judge_trace_id("answer-1") == judge_trace_id("answer-1")
    assert judge_trace_id("answer-1") != judge_trace_id("answer-2")
    assert len(judge_trace_id("answer-1")) == 32


def test_judge_gets_its_own_trace_in_the_answer_session(handlers, langfuse):
    config = JudgeTracer(langfuse, "pk-lf-public").config("answer-1", "thread-1")
    assert config == {
        "callbacks": ["handler"],
        "metadata": {"langfuse_session_id": "thread-1", "answer_id": "answer-1"},
    }
    assert handlers == [
        {
            "public_key": "pk-lf-public",
            "trace_context": {"trace_id": judge_trace_id("answer-1")},
        }
    ]


def test_without_langfuse_nothing_is_sent(handlers):
    tracer = JudgeTracer()
    assert tracer.config("answer-1", "thread-1") == {}
    score(tracer)
    tracer.flush()
    assert handlers == []


def test_answer_without_trace_gets_no_score(langfuse):
    score(JudgeTracer(langfuse, "pk-lf-public"), trace_id=None)
    langfuse.create_score.assert_not_called()


def test_score_marks_the_trace(langfuse):
    score(JudgeTracer(langfuse, "pk-lf-public"))
    langfuse.create_score.assert_called_once_with(
        name="relevance",
        value="RELEVANT",
        trace_id="trace-1",
        score_id="answer-1-relevance",
        data_type="CATEGORICAL",
        comment="Отвечает.",
        metadata={
            "judge_model": "ollama:judge",
            "judge_trace_id": judge_trace_id("answer-1"),
        },
    )


def test_score_failure_is_logged_not_raised(langfuse, caplog):
    langfuse.create_score.side_effect = RuntimeError("Langfuse is down")
    score(JudgeTracer(langfuse, "pk-lf-public"))
    assert "Langfuse score failed for answer answer-1" in caplog.text


def test_flush_failure_is_logged_not_raised(langfuse, caplog):
    langfuse.flush.side_effect = RuntimeError("Langfuse is down")
    JudgeTracer(langfuse, "pk-lf-public").flush()
    assert "Langfuse flush failed" in caplog.text


def test_tracer_without_keys_is_off():
    assert JudgeTracer.from_settings(LangfuseSettings(_env_file=None)) == JudgeTracer()


def test_tracer_with_keys_uses_the_public_key(monkeypatch):
    monkeypatch.setattr(judge_trace, "get_langfuse", lambda settings: "langfuse")
    settings = LangfuseSettings(
        _env_file=None, public_key="pk-lf-public", secret_key="sk-lf-secret"
    )
    assert JudgeTracer.from_settings(settings) == JudgeTracer(
        "langfuse", "pk-lf-public"
    )
