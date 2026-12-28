from dataclasses import asdict, dataclass
from uuid import UUID

import psycopg

from app.db.config import DatabaseSettings
from app.db.connect import connect


class AnswerNotFoundError(Exception):
    pass


@dataclass(frozen=True)
class Answer:
    id: UUID
    thread_id: str
    question: str
    answer: str | None
    model: str
    response_time: float
    input_tokens: int
    output_tokens: int
    model_calls: int
    search_calls: int
    citations: int
    unsupported_citations: int
    stop_reason: str | None
    trace_id: str | None


def save_answer(settings: DatabaseSettings, answer: Answer) -> None:
    with connect(settings) as conn:
        conn.execute(
            """
            INSERT INTO answers (
                id, thread_id, question, answer, model, response_time,
                input_tokens, output_tokens, model_calls, search_calls,
                citations, unsupported_citations, stop_reason, trace_id
            )
            VALUES (
                %(id)s, %(thread_id)s, %(question)s, %(answer)s, %(model)s,
                %(response_time)s, %(input_tokens)s, %(output_tokens)s,
                %(model_calls)s, %(search_calls)s, %(citations)s,
                %(unsupported_citations)s, %(stop_reason)s, %(trace_id)s
            )
            """,
            asdict(answer),
        )


def save_relevance(
    settings: DatabaseSettings,
    answer_id: UUID,
    relevance: str,
    explanation: str,
    judge_model: str,
) -> None:
    with connect(settings) as conn:
        conn.execute(
            """
            UPDATE answers
            SET relevance = %s, relevance_explanation = %s, judge_model = %s
            WHERE id = %s
            """,
            (relevance, explanation, judge_model, answer_id),
        )


def save_feedback(settings: DatabaseSettings, answer_id: UUID, feedback: int) -> None:
    """Store the rating of an answer, replacing an earlier one.

    Raises:
        AnswerNotFoundError: No answer with this id.
    """
    try:
        with connect(settings) as conn:
            conn.execute(
                """
                INSERT INTO feedback (answer_id, feedback) VALUES (%s, %s)
                ON CONFLICT (answer_id)
                DO UPDATE SET feedback = excluded.feedback, created_at = now()
                """,
                (answer_id, feedback),
            )
    except psycopg.errors.ForeignKeyViolation as error:
        raise AnswerNotFoundError(answer_id) from error
