from langchain_core.documents import Document
from pgvector import HalfVector
from pgvector.psycopg import register_vector
from psycopg import sql

from app.db.chunk_table import ChunkTable
from app.db.config import DatabaseSettings
from app.search.rows import READ_COLUMNS, SOURCE_FILTER, connect_read_only, to_documents

QUERY = sql.SQL(
    """
    SELECT {columns}, embedding <=> %(vector)s AS distance
    FROM {table}
    WHERE {source_filter}
    ORDER BY distance
    LIMIT %(limit)s
    """
)


def search_by_vector(
    settings: DatabaseSettings,
    table: ChunkTable,
    vector: list[float],
    *,
    limit: int = 5,
    max_distance: float | None = None,
    source: str | None = None,
) -> list[Document]:
    """Return the chunks nearest to the vector, up to `max_distance`; may be empty.

    Raises:
        psycopg.errors.UndefinedTable: Nothing is indexed for this model yet.
    """
    query = QUERY.format(
        columns=READ_COLUMNS, table=table.name, source_filter=SOURCE_FILTER
    )
    params = {"vector": HalfVector(vector), "limit": limit, "source": source}

    with connect_read_only(settings) as conn:
        register_vector(conn)
        conn.execute("SET LOCAL hnsw.iterative_scan = strict_order")
        rows = conn.execute(query, params).fetchall()

    return to_documents(
        [row for row in rows if max_distance is None or row["distance"] <= max_distance]
    )
