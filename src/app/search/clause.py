import re

from langchain_core.documents import Document
from psycopg import sql

from app.db.chunk_table import ChunkTable
from app.db.config import DatabaseSettings
from app.search.rows import READ_COLUMNS, SOURCE_FILTER, connect_read_only, to_documents

CLAUSE_IN_QUERY = re.compile(r"\b(?:пункт\w*|пп?\.?)\s*(\d+(?:\.\d+)+)", re.IGNORECASE)

QUERY = sql.SQL(
    """
    SELECT {columns}
    FROM (
        SELECT *, row_number() OVER (
            PARTITION BY source ORDER BY position
        ) AS place
        FROM {table}
        WHERE clauses @> ARRAY[%(clause)s] AND {source_filter}
    ) AS found
    WHERE place <= %(limit)s
    ORDER BY source, position
    """
)


def find_clause_number(query: str) -> str | None:
    """Return the clause number the query names ("п. 2.8.3" -> "2.8.3"), if any."""
    match = CLAUSE_IN_QUERY.search(query)

    return match.group(1) if match else None


def search_by_clause(
    settings: DatabaseSettings,
    table: ChunkTable,
    clause: str,
    *,
    limit: int = 5,
    source: str | None = None,
) -> list[Document]:
    """Return the chunks with the clause number, in document order; may be empty.

    Each document gives at most `limit` chunks.

    Raises:
        psycopg.errors.UndefinedTable: Nothing is indexed for this model yet.
    """
    query = QUERY.format(
        columns=READ_COLUMNS, table=table.name, source_filter=SOURCE_FILTER
    )
    params = {"clause": clause, "limit": limit, "source": source}

    with connect_read_only(settings) as conn:
        rows = conn.execute(query, params).fetchall()

    return to_documents(rows)
