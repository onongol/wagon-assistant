import uuid
from dataclasses import replace

import psycopg
import pytest

from app.db.connect import connect
from app.monitoring.db.create_table import create_table
from app.monitoring.db.load import StoredAnswer, load_answer, unjudged_answer_ids
from app.monitoring.db.save import (
    Answer,
    AnswerNotFoundError,
    LlmCall,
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
        conn.execute("DROP TABLE IF EXISTS feedback, llm_calls, answers")


def make_answer(
    question="Какая толщина гребня?",
    trace_id=None,
    answer="Не менее 24 мм [ПР НК В.1, стр. 3]",
    stop_reason="stop",
):
    return Answer(
        id=uuid.uuid4(),
        thread_id="thread-1",
        question=question,
        answer=answer,
        model="ollama:test",
        response_time=1.5,
        input_tokens=100,
        output_tokens=20,
        model_calls=3,
        search_calls=2,
        citations=1,
        unsupported_citations=0,
        stop_reason=stop_reason,
        trace_id=trace_id,
    )


def read_answers(settings):
    with connect(settings) as conn:
        return conn.execute(
            "SELECT id, thread_id, question, answer, model, response_time, "
            "input_tokens, output_tokens, search_calls, citations, "
            "unsupported_citations, relevance, relevance_explanation, "
            "judge_model, trace_id, model_calls, stop_reason "
            "FROM answers ORDER BY created_at"
        ).fetchall()


def read_feedback(settings):
    with connect(settings) as conn:
        return conn.execute(
            "SELECT answer_id, feedback FROM feedback ORDER BY created_at"
        ).fetchall()


@pytest.mark.usefixtures("tables")
def test_save_answer_stores_every_field_without_relevance(settings):
    answer = make_answer(trace_id="trace-1")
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
            None,
            "trace-1",
            3,
            "stop",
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
    save_relevance(
        settings, judged.id, "RELEVANT", "Отвечает на вопрос.", "ollama:judge"
    )
    relevance = {row[0]: row[11:14] for row in read_answers(settings)}
    assert relevance == {
        judged.id: ("RELEVANT", "Отвечает на вопрос.", "ollama:judge"),
        other.id: (None, None, None),
    }


@pytest.mark.usefixtures("tables")
def test_create_table_adds_new_columns_to_old_table(settings):
    with connect(settings) as conn:
        conn.execute(
            "ALTER TABLE answers DROP COLUMN judge_model, DROP COLUMN trace_id, "
            "DROP COLUMN model_calls, DROP COLUMN stop_reason, "
            "ALTER COLUMN answer SET NOT NULL"
        )
    create_table(settings)
    answer = make_answer(trace_id="trace-1")
    save_answer(settings, answer)
    save_relevance(settings, answer.id, "RELEVANT", "Отвечает.", "ollama:judge")
    assert read_answers(settings)[0][11:] == (
        "RELEVANT",
        "Отвечает.",
        "ollama:judge",
        "trace-1",
        3,
        "stop",
    )
    save_answer(settings, make_answer(answer=None, stop_reason="timeout"))


@pytest.mark.usefixtures("tables")
def test_load_answer_returns_what_the_judge_needs(settings):
    answer = make_answer(trace_id="trace-1")
    save_answer(settings, answer)
    assert load_answer(settings, answer.id) == StoredAnswer(
        thread_id="thread-1",
        question="Какая толщина гребня?",
        answer="Не менее 24 мм [ПР НК В.1, стр. 3]",
        trace_id="trace-1",
        relevance=None,
    )
    save_relevance(settings, answer.id, "RELEVANT", "Отвечает.", "ollama:judge")
    assert load_answer(settings, answer.id).relevance == "RELEVANT"


@pytest.mark.usefixtures("tables")
def test_load_unknown_answer_fails(settings):
    with pytest.raises(AnswerNotFoundError):
        load_answer(settings, uuid.uuid4())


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


@pytest.mark.usefixtures("tables")
def test_unjudged_answer_ids_skips_judged_ones(settings):
    first, judged, last = make_answer("Первый"), make_answer("Второй"), make_answer()
    for answer in (first, judged, last):
        save_answer(settings, answer)
    save_relevance(settings, judged.id, "RELEVANT", "Отвечает.", "ollama:judge")
    assert unjudged_answer_ids(settings) == [first.id, last.id]


@pytest.mark.usefixtures("tables")
def test_unjudged_answer_ids_skips_turns_without_an_answer(settings):
    save_answer(settings, make_answer(answer=None, stop_reason="timeout"))
    assert unjudged_answer_ids(settings) == []


@pytest.mark.usefixtures("tables")
def test_save_answer_stores_its_model_calls(settings):
    calls = (LlmCall(1, 100, 10, 1.5, True), LlmCall(2, None, None, 60.0, None))
    answer = replace(make_answer(), llm_calls=calls)
    save_answer(settings, answer)
    with connect(settings) as conn:
        rows = conn.execute(
            "SELECT answer_id, step, input_tokens, output_tokens, seconds, "
            "has_tool_calls FROM llm_calls ORDER BY step"
        ).fetchall()
    assert rows == [
        (answer.id, 1, 100, 10, 1.5, True),
        (answer.id, 2, None, None, 60.0, None),
    ]
