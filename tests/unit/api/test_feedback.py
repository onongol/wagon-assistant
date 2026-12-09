import uuid

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.dependencies import get_db_settings
from app.api.routers import feedback
from app.monitoring.db.save import AnswerNotFoundError

DB_SETTINGS = object()


@pytest.fixture
def saved(monkeypatch):
    calls = []

    def fake_save(db_settings, answer_id, value):
        calls.append((db_settings, answer_id, value))

    monkeypatch.setattr(feedback, "save_feedback", fake_save)
    return calls


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(feedback.router)
    app.dependency_overrides[get_db_settings] = lambda: DB_SETTINGS
    return TestClient(app)


@pytest.mark.parametrize("value", [1, -1])
def test_rating_is_saved_with_no_content(client, saved, value):
    answer_id = uuid.uuid4()
    response = client.post(
        "/feedback", json={"answer_id": str(answer_id), "feedback": value}
    )
    assert (response.status_code, response.content) == (204, b"")
    assert saved == [(DB_SETTINGS, answer_id, value)]


def test_unknown_answer_is_not_found(client, monkeypatch):
    def fake_save(db_settings, answer_id, value):
        raise AnswerNotFoundError(answer_id)

    monkeypatch.setattr(feedback, "save_feedback", fake_save)
    response = client.post(
        "/feedback", json={"answer_id": str(uuid.uuid4()), "feedback": 1}
    )
    assert (response.status_code, response.json()) == (
        404,
        {"detail": "Ответ не найден."},
    )


@pytest.mark.parametrize(
    "body",
    [
        {"answer_id": str(uuid.uuid4()), "feedback": 0},
        {"answer_id": str(uuid.uuid4()), "feedback": 2},
        {"answer_id": "not-a-uuid", "feedback": 1},
        {"answer_id": str(uuid.uuid4())},
    ],
    ids=["zero", "two", "bad-uuid", "no-feedback"],
)
def test_invalid_request_is_rejected_without_saving(client, saved, body):
    response = client.post("/feedback", json=body)
    assert response.status_code == 422
    assert saved == []
