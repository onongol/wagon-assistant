from langchain_core.documents import Document
from psycopg import sql

from app.db.chunk_table import TEXT_CONFIG, ChunkTable
from app.search.rows import READ_COLUMNS, SOURCE_FILTER, ReadConnection, to_documents

MATCH = sql.SQL(
    """COALESCE(cardinality(ARRAY(
        SELECT unnest(q.stems) INTERSECT SELECT unnest(chunk.stems)
    ))::float / NULLIF(cardinality(q.stems), 0), 0)"""
)
# greatest(...) folds "match > 0" into the min_match check: match is 0 or >= 1/n
QUERY = sql.SQL(
    """
    WITH q AS (
        SELECT tsvector_to_array(to_tsvector({config}, %(query)s)) AS stems
    )
    SELECT {columns},
           content <@> to_bm25query(%(query)s, %(index)s) AS bm25,
           {match} AS match
    FROM {table} AS chunk, q
    WHERE {match} >= greatest(%(min_match)s, 1e-9) AND {source_filter}
    ORDER BY bm25
    LIMIT %(limit)s
    """
)


def search_by_text(
    conn: ReadConnection,
    table: ChunkTable,
    query: str,
    *,
    limit: int = 5,
    min_match: float = 0.0,
    source: str | None = None,
) -> list[Document]:
    """Return the chunks by BM25, best first; may be empty.

    `match` is the share of query stems in the chunk; below `min_match` or 0
    the chunk is left out.

    Raises:
        psycopg.errors.UndefinedTable: Nothing is indexed for this model yet.
        psycopg.errors.UndefinedColumn: The table was indexed before the stems
            column existed; index the documents again.
    """
    search = QUERY.format(
        config=sql.Literal(TEXT_CONFIG),
        columns=READ_COLUMNS,
        match=MATCH,
        table=table.name,
        source_filter=SOURCE_FILTER,
    )
    params = {
        "query": query,
        "index": table.bm25_index,
        "limit": limit,
        "min_match": min_match,
        "source": source,
    }

    rows = conn.execute(search, params).fetchall()

    # <@> is the negated BM25 score, so the index can sort ascending
    for row in rows:
        row["score"] = -row.pop("bm25")
    return to_documents(rows)
