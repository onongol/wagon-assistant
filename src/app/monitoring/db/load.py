from dataclasses import dataclass
from uuid import UUID

from psycopg.rows import class_row

from app.db.config import DatabaseSettings
from app.db.connect import connect
from app.monitoring.db.save import AnswerNotFoundError


@dataclass(frozen=True)
class StoredAnswer:
    thread_id: str
    question: str
    answer: str | None
    trace_id: str | None
    relevance: str | None


def load_answer(settings: DatabaseSettings, answer_id: UUID) -> StoredAnswer:
    """Read what the judge needs about an answer.

    Raises:
        AnswerNotFoundError: No answer with this id.
    """
    with (
        connect(settings) as conn,
        conn.cursor(row_factory=class_row(StoredAnswer)) as cur,
    ):
        cur.execute(
            """
            SELECT thread_id, question, answer, trace_id, relevance
            FROM answers
            WHERE id = %s
            """,
            (answer_id,),
        )
        row = cur.fetchone()
    if row is None:
        raise AnswerNotFoundError(answer_id)
    return row


def unjudged_answer_ids(settings: DatabaseSettings) -> list[UUID]:
    with connect(settings) as conn:
        rows = conn.execute(
            """
            SELECT id FROM answers
            WHERE relevance IS NULL AND answer IS NOT NULL
            ORDER BY created_at
            """
        ).fetchall()
    return [answer_id for (answer_id,) in rows]
