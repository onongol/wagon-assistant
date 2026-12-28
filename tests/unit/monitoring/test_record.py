import uuid
from types import SimpleNamespace

import pytest

from app.monitoring import record
from app.monitoring.record import record_answer

ANSWER = SimpleNamespace(id=uuid.uuid4(), answer="Не менее 25 мм.")


@pytest.fixture
def steps(monkeypatch):
    calls = []
    monkeypatch.setattr(
        record, "save_answer", lambda settings, answer: calls.append(("save", answer))
    )
    monkeypatch.setattr(
        record, "enqueue_judge", lambda answer_id: calls.append(("queue", answer_id))
    )
    return calls


def test_saves_then_queues_the_judge(steps):
    record_answer("db", ANSWER)
    assert steps == [("save", ANSWER), ("queue", ANSWER.id)]


def test_turn_without_an_answer_is_not_judged(steps):
    failed = SimpleNamespace(id=uuid.uuid4(), answer=None)
    record_answer("db", failed)
    assert steps == [("save", failed)]


def test_broker_failure_is_logged_not_raised(steps, monkeypatch, caplog):
    def broker_down(answer_id):
        raise ConnectionError("Redis is down")

    monkeypatch.setattr(record, "enqueue_judge", broker_down)
    record_answer("db", ANSWER)
    assert steps == [("save", ANSWER)]
    assert f"Could not queue the judge for answer {ANSWER.id}" in caplog.text


def test_failed_save_queues_nothing(steps, monkeypatch):
    def db_down(settings, answer):
        raise OSError("Postgres is down")

    monkeypatch.setattr(record, "save_answer", db_down)
    with pytest.raises(OSError):
        record_answer("db", ANSWER)
    assert steps == []
