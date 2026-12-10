from langchain_core.documents import Document
from pgvector import HalfVector
from pgvector.psycopg import register_vector
from psycopg import sql

from app.db.config import DatabaseSettings
from app.db.connect import bm25_index_name, connect, table_name


def save_chunk(
    settings: DatabaseSettings,
    embedding_model: str,
    chunks: list[Document],
    vectors: list[list[float]],
) -> None:
    """Save chunks and their vectors, replacing the model's existing table.

    The old table is dropped and the new one filled in a single transaction,
    so a failure keeps the previous data.

    Raises:
        ValueError: There are no chunks, or the number of vectors differs.
    """
    if not chunks:
        raise ValueError("No chunks to index")

    table = table_name(embedding_model)

    rows = [
        {
            "id": chunk.id,
            "content": chunk.page_content,
            "embedding": HalfVector(vector),
            **chunk.metadata,
        }
        for chunk, vector in zip(chunks, vectors, strict=True)
    ]

    with connect(settings) as conn:
        register_vector(conn)
        conn.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(table))
        conn.execute(
            sql.SQL(
                """
                CREATE TABLE {} (
                    id text PRIMARY KEY,
                    source text NOT NULL,
                    position integer NOT NULL,
                    section text NOT NULL,
                    page integer NOT NULL,
                    page_end integer NOT NULL,
                    clauses text[] NOT NULL,
                    content text NOT NULL,
                    embedding halfvec({}) NOT NULL
                )
                """
            ).format(table, sql.Literal(len(vectors[0])))
        )
        with conn.cursor() as cur:
            cur.executemany(
                sql.SQL(
                    """
                    INSERT INTO {} (
                        id, source, position, section, page, page_end, clauses,
                        content, embedding
                    )
                    VALUES (
                        %(id)s, %(source)s, %(position)s, %(section)s, %(page)s,
                        %(page_end)s, %(clauses)s, %(content)s, %(embedding)s
                    )
                    """
                ).format(table),
                rows,
            )
        conn.execute(
            sql.SQL(
                "CREATE INDEX ON {} USING hnsw (embedding halfvec_cosine_ops)"
            ).format(table)
        )
        conn.execute(
            sql.SQL(
                "CREATE INDEX {} ON {} USING bm25 (content) "
                "WITH (text_config = 'russian')"
            ).format(sql.Identifier(bm25_index_name(embedding_model)), table)
        )
        conn.execute(sql.SQL("CREATE INDEX ON {} USING gin (clauses)").format(table))
