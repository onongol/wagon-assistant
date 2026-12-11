from langchain_core.documents import Document
from psycopg import sql
from psycopg.rows import dict_row

from app.db.config import DatabaseSettings
from app.db.connect import bm25_index_name, connect, table_name


def search_by_text(
    settings: DatabaseSettings,
    embedding_model: str,
    query: str,
    limit: int = 5,
    min_match: float = 0.0,
    source: str | None = None,
) -> list[Document]:
    """Return the chunks with the highest BM25 score, best first.

    `match` in the metadata is the share of the query word stems found in
    the chunk. Chunks without any query word or with `match` below
    `min_match` are left out, so the list may be empty. With `source`, only
    documents whose name contains it are searched.

    Raises:
        psycopg.errors.UndefinedTable: Nothing is indexed for this model yet.
    """
    search = sql.SQL(
        """
        WITH query AS (
            SELECT tsvector_to_array(to_tsvector('russian', %(query)s)) AS stems
        )
        SELECT id, source, section, page, page_end, content,
               -(content <@> to_bm25query(%(query)s, %(index)s)) AS score,
               shared.match
        FROM {}, query, LATERAL (
            SELECT COALESCE(cardinality(ARRAY(
                SELECT unnest(query.stems)
                INTERSECT
                SELECT unnest(tsvector_to_array(to_tsvector('russian', content)))
            ))::float / NULLIF(cardinality(query.stems), 0), 0) AS match
        ) AS shared
        WHERE shared.match > 0 AND shared.match >= %(min_match)s
          AND (
              %(source)s::text IS NULL
              OR strpos(lower(source), lower(%(source)s)) > 0
          )
        ORDER BY content <@> to_bm25query(%(query)s, %(index)s)
        LIMIT %(limit)s
        """
    ).format(table_name(embedding_model))
    params = {
        "query": query,
        "index": bm25_index_name(embedding_model),
        "limit": limit,
        "min_match": min_match,
        "source": source,
    }

    with connect(settings) as conn:
        conn.read_only = True
        with conn.cursor(row_factory=dict_row) as cur:
            rows = cur.execute(search, params).fetchall()

    return [
        Document(id=row.pop("id"), page_content=row.pop("content"), metadata=row)
        for row in rows
    ]
