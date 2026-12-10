from langchain_core.documents import Document
from psycopg import sql
from psycopg.rows import dict_row

from app.db.config import DatabaseSettings
from app.db.connect import connect, table_name


def search_by_clause(
    settings: DatabaseSettings,
    embedding_model: str,
    clause: str,
    limit: int = 5,
) -> list[Document]:
    """Return the chunks that contain the clause number ("2.8.3").

    Chunks come in document order, so a clause that runs over several chunks
    starts with the chunk where it begins. The list is empty if no chunk has
    the number.

    Raises:
        psycopg.errors.UndefinedTable: Nothing is indexed for this model yet.
    """
    query = sql.SQL(
        """
        SELECT id, source, section, page, page_end, content
        FROM {}
        WHERE clauses @> ARRAY[%(clause)s]
        ORDER BY source, split_part(id, ':', -1)::int
        LIMIT %(limit)s
        """
    ).format(table_name(embedding_model))

    with connect(settings) as conn:
        conn.read_only = True
        with conn.cursor(row_factory=dict_row) as cur:
            rows = cur.execute(query, {"clause": clause, "limit": limit}).fetchall()

    return [
        Document(id=row.pop("id"), page_content=row.pop("content"), metadata=row)
        for row in rows
    ]
