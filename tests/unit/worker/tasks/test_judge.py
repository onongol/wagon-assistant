import uuid

import httpx
import psycopg
import pytest
from celery.exceptions import SoftTimeLimitExceeded
from ollama import ResponseError

from app.monitoring.db.load import StoredAnswer
from app.monitoring.judge import Evaluation
from app.monitoring.judge_model import Judge
from app.worker.tasks import judge as judge_task
from app.worker.tasks.retry import TemporaryModelError

ANSWER_ID = str(uuid.uuid4())
EVALUATION = Evaluation(explanation="Отвечает на вопрос.", relevance="RELEVANT")


def stored(trace_id="trace-1", relevance=None):
    return StoredAnswer(
        thread_id="thread-1",
        question="Какая толщина гребня?",
        answer="Не менее 25 мм.",
        trace_id=trace_id,
        relevance=relevance,
    )


class FakeTracer:
    def __init__(self):
        self.configs = []
        self.scores = []
        self.flushed = False

    def config(self, answer_id, thread_id):
        self.configs.append((answer_id, thread_id))
        return {"callbacks": ["handler"]}

    def score(self, *args):
        self.scores.append(args)

    def flush(self):
        self.flushed = True


@pytest.fixture
def tracer(monkeypatch):
    fake = FakeTracer()
    monkeypatch.setattr(judge_task, "_tracer", lambda: fake)
    return fake


@pytest.fixture
def calls(monkeypatch, tracer):
    recorded = {"evaluated": [], "saved": [], "answer": stored()}

    def fake_evaluate(judge, question, text, config):
        recorded["evaluated"].append((judge, question, text, config))
        return EVALUATION

    monkeypatch.setattr(judge_task, "_db_settings", lambda: "db")
    monkeypatch.setattr(judge_task, "_judge", lambda: Judge("judge", "ollama:judge"))
    monkeypatch.setattr(judge_task, "load_answer", lambda s, i: recorded["answer"])
    monkeypatch.setattr(judge_task, "evaluate_answer", fake_evaluate)
    monkeypatch.setattr(
        judge_task, "save_relevance", lambda *args: recorded["saved"].append(args)
    )
    return recorded


def run():
    judge_task.judge_answer.run(ANSWER_ID)


def test_judges_in_its_own_trace_and_saves(calls, tracer):
    run()
    assert tracer.configs == [(ANSWER_ID, "thread-1")]
    assert calls["evaluated"] == [
        (
            "judge",
            "Какая толщина гребня?",
            "Не менее 25 мм.",
            {"callbacks": ["handler"]},
        )
    ]
    assert calls["saved"] == [
        ("db", uuid.UUID(ANSWER_ID), "RELEVANT", "Отвечает на вопрос.", "ollama:judge")
    ]


def test_scores_and_flushes_the_trace(calls, tracer):
    run()
    assert tracer.scores == [
        ("trace-1", ANSWER_ID, "RELEVANT", "Отвечает на вопрос.", "ollama:judge")
    ]
    assert tracer.flushed


def test_already_judged_answer_is_skipped(calls, tracer):
    calls["answer"] = stored(relevance="RELEVANT")
    run()
    assert (calls["evaluated"], calls["saved"], tracer.configs) == ([], [], [])


def test_judge_failure_saves_nothing_but_flushes(calls, tracer, monkeypatch):
    def model_down(*args):
        raise ConnectionError("Failed to connect to Ollama")

    monkeypatch.setattr(judge_task, "evaluate_answer", model_down)
    with pytest.raises(ConnectionError):
        run()
    assert (calls["saved"], tracer.scores) == ([], [])
    assert tracer.flushed


def test_overloaded_model_is_retried(calls, tracer, monkeypatch):
    def overloaded(*args):
        raise ResponseError("model is loading", 503)

    monkeypatch.setattr(judge_task, "evaluate_answer", overloaded)
    with pytest.raises(TemporaryModelError, match="model is loading"):
        run()
    assert calls["saved"] == []
    assert tracer.flushed


def test_soft_time_limit_saves_nothing_but_flushes(calls, tracer, monkeypatch):
    def hung_model(*args):
        raise SoftTimeLimitExceeded()

    monkeypatch.setattr(judge_task, "evaluate_answer", hung_model)
    with pytest.raises(SoftTimeLimitExceeded):
        run()
    assert (calls["saved"], tracer.scores) == ([], [])
    assert tracer.flushed


def test_soft_time_limit_comes_before_the_hard_one():
    task = judge_task.judge_answer
    assert (task.soft_time_limit, task.time_limit) == (300, 330)
    assert not issubclass(SoftTimeLimitExceeded, task.autoretry_for)


def test_retries_connection_errors_for_about_half_an_hour():
    task = judge_task.judge_answer
    assert set(task.autoretry_for) == {
        ConnectionError,
        httpx.NetworkError,
        httpx.RemoteProtocolError,
        httpx.TimeoutException,
        psycopg.OperationalError,
        TemporaryModelError,
    }
    assert (task.retry_backoff, task.retry_backoff_max, task.max_retries) == (
        60,
        600,
        8,
    )
