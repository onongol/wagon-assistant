import uuid

import psycopg
import pytest

from app.db.connect import connect
from app.monitoring.db.create_table import create_table
from app.monitoring.db.save import (
    Answer,
    AnswerNotFoundError,
    save_answer,
    save_feedback,
    save_relevance,
)

pytestmark = pytest.mark.integration


@pytest.fixture
def tables(settings):
    create_table(settings)
    yield
    with connect(settings) as conn:
        conn.execute("DROP TABLE IF EXISTS feedback, answers")


def make_answer(question="Какая толщина гребня?"):
    return Answer(
        id=uuid.uuid4(),
        thread_id="thread-1",
        question=question,
        answer="Не менее 24 мм [ПР НК В.1, стр. 3]",
        model="ollama:test",
        response_time=1.5,
        input_tokens=100,
        output_tokens=20,
        search_calls=2,
        citations=1,
        unsupported_citations=0,
    )


def read_answers(settings):
    with connect(settings) as conn:
        return conn.execute(
            "SELECT id, thread_id, question, answer, model, response_time, "
            "input_tokens, output_tokens, search_calls, citations, "
            "unsupported_citations, relevance, "
            "relevance_explanation FROM answers ORDER BY created_at"
        ).fetchall()


def read_feedback(settings):
    with connect(settings) as conn:
        return conn.execute(
            "SELECT answer_id, feedback FROM feedback ORDER BY created_at"
        ).fetchall()


@pytest.mark.usefixtures("tables")
def test_save_answer_stores_every_field_without_relevance(settings):
    answer = make_answer()
    save_answer(settings, answer)
    assert read_answers(settings) == [
        (
            answer.id,
            "thread-1",
            "Какая толщина гребня?",
            "Не менее 24 мм [ПР НК В.1, стр. 3]",
            "ollama:test",
            1.5,
            100,
            20,
            2,
            1,
            0,
            None,
            None,
        )
    ]


@pytest.mark.usefixtures("tables")
def test_create_table_again_keeps_rows(settings):
    answer = make_answer()
    save_answer(settings, answer)
    save_feedback(settings, answer.id, 1)
    create_table(settings)
    assert [row[0] for row in read_answers(settings)] == [answer.id]
    assert read_feedback(settings) == [(answer.id, 1)]


@pytest.mark.usefixtures("tables")
def test_save_relevance_updates_only_that_answer(settings):
    judged, other = make_answer("Первый"), make_answer("Второй")
    save_answer(settings, judged)
    save_answer(settings, other)
    save_relevance(settings, judged.id, "RELEVANT", "Отвечает на вопрос.")
    relevance = {row[0]: (row[11], row[12]) for row in read_answers(settings)}
    assert relevance == {
        judged.id: ("RELEVANT", "Отвечает на вопрос."),
        other.id: (None, None),
    }


@pytest.mark.usefixtures("tables")
@pytest.mark.parametrize("value", [1, -1])
def test_save_feedback_stores_rating(settings, value):
    answer = make_answer()
    save_answer(settings, answer)
    save_feedback(settings, answer.id, value)
    assert read_feedback(settings) == [(answer.id, value)]


@pytest.mark.usefixtures("tables")
def test_second_feedback_replaces_first(settings):
    answer = make_answer()
    save_answer(settings, answer)
    save_feedback(settings, answer.id, 1)
    save_feedback(settings, answer.id, -1)
    assert read_feedback(settings) == [(answer.id, -1)]


@pytest.mark.usefixtures("tables")
def test_feedback_is_kept_per_answer(settings):
    first, second = make_answer("Первый"), make_answer("Второй")
    save_answer(settings, first)
    save_answer(settings, second)
    save_feedback(settings, first.id, 1)
    save_feedback(settings, second.id, -1)
    assert sorted(read_feedback(settings)) == sorted([(first.id, 1), (second.id, -1)])


@pytest.mark.usefixtures("tables")
def test_feedback_for_unknown_answer_fails(settings):
    with pytest.raises(AnswerNotFoundError):
        save_feedback(settings, uuid.uuid4(), 1)
    assert read_feedback(settings) == []


@pytest.mark.usefixtures("tables")
@pytest.mark.parametrize("value", [0, 2, -5])
def test_feedback_other_than_plus_or_minus_one_fails(settings, value):
    answer = make_answer()
    save_answer(settings, answer)
    with pytest.raises(psycopg.errors.CheckViolation):
        save_feedback(settings, answer.id, value)
    assert read_feedback(settings) == []
