from langchain_core.documents import Document
from pgvector import HalfVector
from pgvector.psycopg import register_vector

from app.db.chunk_table import ChunkTable
from app.db.config import DatabaseSettings
from app.db.connect import connect
from app.indexing.chunk_fields import CONTENT, EMBEDDING, ID


def save_chunks(
    settings: DatabaseSettings,
    table: ChunkTable,
    chunks: list[Document],
    vectors: list[list[float]],
) -> None:
    """Replace the table in one transaction; a failure keeps the old data.

    Raises:
        ValueError: No chunks, or a different number of vectors.
    """
    if not chunks:
        raise ValueError("No chunks to index")

    rows = [
        {
            ID: chunk.id,
            CONTENT: chunk.page_content,
            EMBEDDING: HalfVector(vector),
            **chunk.metadata,
        }
        for chunk, vector in zip(chunks, vectors, strict=True)
    ]

    with connect(settings) as conn:
        register_vector(conn)
        table.drop(conn)
        table.create(conn, dimensions=len(vectors[0]))
        table.insert(conn, rows)
        table.create_indexes(conn)
