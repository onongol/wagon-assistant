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
    answer: str
    model: str
    response_time: float
    input_tokens: int
    output_tokens: int
    search_calls: int
    citations: int
    unsupported_citations: int


def save_answer(settings: DatabaseSettings, answer: Answer) -> None:
    with connect(settings) as conn:
        conn.execute(
            """
            INSERT INTO answers (
                id, thread_id, question, answer, model, response_time,
                input_tokens, output_tokens, search_calls, citations,
                unsupported_citations
            )
            VALUES (
                %(id)s, %(thread_id)s, %(question)s, %(answer)s, %(model)s,
                %(response_time)s, %(input_tokens)s, %(output_tokens)s,
                %(search_calls)s, %(citations)s, %(unsupported_citations)s
            )
            """,
            asdict(answer),
        )


def save_relevance(
    settings: DatabaseSettings, answer_id: UUID, relevance: str, explanation: str
) -> None:
    with connect(settings) as conn:
        conn.execute(
            """
            UPDATE answers
            SET relevance = %s, relevance_explanation = %s
            WHERE id = %s
            """,
            (relevance, explanation, answer_id),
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
