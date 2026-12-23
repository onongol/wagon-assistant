import uuid

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.dependencies import get_chat_service
from app.api.routers import chat
from app.chat_service import Reply
from app.search.citations import CitedAnswer

QUESTION = "Какая толщина гребня допускается?"
SOURCE = {"document": "ПР НК", "page": 12, "page_end": 12}
ANSWER_ID = uuid.uuid4()


class FakeService:
    def __init__(self):
        self.calls = []

    async def answer(self, question, thread_id):
        self.calls.append((question, thread_id))
        cited = CitedAnswer(
            text="Не менее 25 мм [ПР НК, стр. 12].",
            citations=["a1b2c3"],
            sources=[SOURCE],
            unsupported=[],
        )
        return Reply(ANSWER_ID, cited)


def make_client(service):
    app = FastAPI()
    app.include_router(chat.router)
    app.dependency_overrides[get_chat_service] = lambda: service
    return TestClient(app)


@pytest.fixture
def service():
    return FakeService()


def test_answer_has_schema_and_cited_sources(service):
    response = make_client(service).post(
        "/chat", json={"question": QUESTION, "thread_id": "t-1"}
    )

    assert response.status_code == 200
    body = response.json()
    assert body.keys() == chat.ChatAnswer.model_fields.keys()
    assert body["answer_id"] == str(ANSWER_ID)
    assert body["question"] == QUESTION
    assert body["thread_id"] == "t-1"
    assert body["answer"] == "Не менее 25 мм [ПР НК, стр. 12]."
    assert body["sources"] == [SOURCE]
    assert body["unsupported_citations"] == []
    assert service.calls == [(QUESTION, "t-1")]


def test_empty_question_is_rejected(service):
    response = make_client(service).post("/chat", json={"question": ""})

    assert response.status_code == 422
    assert service.calls == []


def test_longest_allowed_question_is_answered(service):
    question = "а" * 4000

    response = make_client(service).post(
        "/chat", json={"question": question, "thread_id": "t-1"}
    )

    assert response.status_code == 200
    assert service.calls == [(question, "t-1")]


def test_too_long_question_is_rejected(service):
    response = make_client(service).post("/chat", json={"question": "а" * 4001})

    assert response.status_code == 422
    assert service.calls == []
