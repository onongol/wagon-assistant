from langchain_core.documents import Document
from pgvector import HalfVector
from pgvector.psycopg import register_vector
from psycopg import sql
from psycopg.rows import dict_row

from app.db.config import DatabaseSettings
from app.db.connect import connect, table_name


def search_by_vector(
    settings: DatabaseSettings,
    embedding_model: str,
    vector: list[float],
    limit: int = 5,
    max_distance: float | None = None,
    source: str | None = None,
) -> list[Document]:
    """Return the chunks closest to the vector, nearest first.

    Chunks farther than `max_distance` are left out, so the list may be empty.
    With `source`, only documents whose name contains it are searched.

    Raises:
        psycopg.errors.UndefinedTable: Nothing is indexed for this model yet.
    """
    query = sql.SQL(
        """
        SELECT id, source, section, page, page_end, content,
               embedding <=> %(vector)s AS distance
        FROM {}
        WHERE %(source)s::text IS NULL
           OR strpos(lower(source), lower(%(source)s)) > 0
        ORDER BY distance
        LIMIT %(limit)s
        """
    ).format(table_name(embedding_model))

    with connect(settings) as conn:
        conn.read_only = True
        register_vector(conn)
        conn.execute("SET LOCAL hnsw.iterative_scan = strict_order")
        with conn.cursor(row_factory=dict_row) as cur:
            rows = cur.execute(
                query,
                {"vector": HalfVector(vector), "limit": limit, "source": source},
            ).fetchall()

    return [
        Document(id=row.pop("id"), page_content=row.pop("content"), metadata=row)
        for row in rows
        if max_distance is None or row["distance"] <= max_distance
    ]
