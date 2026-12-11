import re

from langchain_core.documents import Document
from psycopg import sql
from psycopg.rows import dict_row

from app.db.config import DatabaseSettings
from app.db.connect import connect, table_name

CLAUSE_IN_QUERY = re.compile(r"\b(?:пункт\w*|пп?\.?)\s*(\d+(?:\.\d+)+)", re.IGNORECASE)


def find_clause_number(query: str) -> str | None:
    """Return the clause number the query names ("п. 2.8.3" -> "2.8.3"), if any."""
    match = CLAUSE_IN_QUERY.search(query)

    return match.group(1) if match else None


def search_by_clause(
    settings: DatabaseSettings,
    embedding_model: str,
    clause: str,
    limit: int = 5,
    source: str | None = None,
) -> list[Document]:
    """Return the chunks that contain the clause number ("2.8.3").

    Chunks come in document order, so a clause that runs over several chunks
    starts with the chunk where it begins. Each document gives at most `limit`
    chunks, so a long clause in one document does not hide the same number in
    another. The list is empty if no chunk has the number. With `source`, only
    documents whose name contains it are searched.

    Raises:
        psycopg.errors.UndefinedTable: Nothing is indexed for this model yet.
    """
    query = sql.SQL(
        """
        SELECT id, source, section, page, page_end, content
        FROM (
            SELECT *, row_number() OVER (
                PARTITION BY source ORDER BY position
            ) AS place
            FROM {}
            WHERE clauses @> ARRAY[%(clause)s]
              AND (
                  %(source)s::text IS NULL
                  OR strpos(lower(source), lower(%(source)s)) > 0
              )
        ) AS found
        WHERE place <= %(limit)s
        ORDER BY source, position
        """
    ).format(table_name(embedding_model))

    with connect(settings) as conn:
        conn.read_only = True
        with conn.cursor(row_factory=dict_row) as cur:
            rows = cur.execute(
                query, {"clause": clause, "limit": limit, "source": source}
            ).fetchall()

    return [
        Document(id=row.pop("id"), page_content=row.pop("content"), metadata=row)
        for row in rows
    ]
