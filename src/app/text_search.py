from langchain_core.documents import Document
from psycopg import sql
from psycopg.rows import dict_row

from app.db_config import DatabaseSettings
from app.db_connect import bm25_index_name, connect, table_name


def search_by_text(
    settings: DatabaseSettings,
    embedding_model: str,
    query: str,
    limit: int = 5,
) -> list[Document]:
    """Return the chunks with the highest BM25 score, best first.

    Chunks without any query word are left out, so the list may be empty.

    Raises:
        psycopg.errors.UndefinedTable: Nothing is indexed for this model yet.
    """
    search = sql.SQL(
        """
        SELECT id, source, section, page, page_end, content,
               -(content <@> to_bm25query(%(query)s, %(index)s)) AS score
        FROM {}
        ORDER BY content <@> to_bm25query(%(query)s, %(index)s)
        LIMIT %(limit)s
        """
    ).format(table_name(embedding_model))
    params = {"query": query, "index": bm25_index_name(embedding_model), "limit": limit}

    with connect(settings) as conn:
        conn.read_only = True
        with conn.cursor(row_factory=dict_row) as cur:
            rows = cur.execute(search, params).fetchall()

    return [
        Document(id=row.pop("id"), page_content=row.pop("content"), metadata=row)
        for row in rows
    ]
