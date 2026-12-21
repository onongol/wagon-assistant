from collections.abc import Callable

import psycopg
from langchain_core.documents import Document
from pgvector import HalfVector
from pgvector.psycopg import register_vector
from psycopg import sql

from app.db.chunk_table import ChunkTable, SchemaMismatchError
from app.db.queries import fetch_flag
from app.db.source_table import SourceTable
from app.indexing.chunk_fields import CONTENT, EMBEDDING, ID, SOURCE

TRY_LOCK = "SELECT pg_try_advisory_lock(hashtextextended(%s, 0))"
ADD_FOREIGN_KEY = (
    "ALTER TABLE {chunks} ADD FOREIGN KEY ({source}) "
    "REFERENCES {sources} ({source}) ON DELETE CASCADE"
)
HAS_FOREIGN_KEY = (
    "SELECT EXISTS (SELECT FROM pg_constraint WHERE contype = 'f' "
    "AND conrelid = to_regclass(%s) AND confrelid = to_regclass(%s))"
)


class IngestRunningError(Exception):
    pass


class IndexStore:
    """The chunk table and its source registry of one embedding model.

    Expects an autocommit connection: each write method is its own
    transaction, and the lock lasts until the connection closes.
    """

    def __init__(self, conn: psycopg.Connection, embedding_model: str) -> None:
        self._conn = conn
        self._chunks = ChunkTable(embedding_model)
        self._sources = SourceTable(embedding_model)
        register_vector(conn)

    def lock(self) -> None:
        """Hold the ingest lock of this index until the connection closes.

        Raises:
            IngestRunningError: Another connection holds the lock.
        """
        name = self._chunks.name.as_string(self._conn)
        if not fetch_flag(self._conn, TRY_LOCK, [name]):
            raise IngestRunningError("Another ingest into this index is running")

    def prepare(self, dimensions: Callable[[], int], *, rebuild: bool = False) -> None:
        """Create missing tables, then check the stored schema.

        With `rebuild`, the tables are dropped and created empty in the same
        transaction. `dimensions` is called only when the tables are created,
        before anything is dropped.

        Raises:
            SchemaMismatchError: Columns differ or the foreign key is missing.
        """
        if rebuild or not self._chunks.exists(self._conn):
            size = dimensions()
            with self._conn.transaction():
                self._chunks.drop(self._conn)
                self._sources.drop(self._conn)
                self._sources.create(self._conn)
                self._chunks.create(self._conn, dimensions=size)
                self._conn.execute(self._foreign_key_query())
                self._chunks.create_indexes(self._conn)

        self._chunks.check_columns(self._conn)
        if not self._has_foreign_key():
            chunks = self._chunks.name.as_string(self._conn)
            sources = self._sources.name.as_string(self._conn)
            raise SchemaMismatchError(
                f"{chunks} has no foreign key to {sources}: run `make reindex`"
            )

    def indexed(self) -> dict[str, str]:
        return self._sources.indexed(self._conn)

    def replace(
        self,
        source: str,
        chunks: list[Document],
        vectors: list[list[float]],
        chunks_hash: str,
    ) -> None:
        rows = [
            {
                ID: chunk.id,
                CONTENT: chunk.page_content,
                EMBEDDING: HalfVector(vector),
                **chunk.metadata,
            }
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        with self._conn.transaction():
            self._sources.upsert(self._conn, source, chunks_hash, len(chunks))
            self._chunks.delete_source(self._conn, source)
            self._chunks.insert(self._conn, rows)

    def delete(self, source: str) -> None:
        self._sources.delete(self._conn, source)

    def _foreign_key_query(self) -> sql.Composed:
        return sql.SQL(ADD_FOREIGN_KEY).format(
            chunks=self._chunks.name,
            sources=self._sources.name,
            source=sql.Identifier(SOURCE),
        )

    def _has_foreign_key(self) -> bool:
        names = [
            self._chunks.name.as_string(self._conn),
            self._sources.name.as_string(self._conn),
        ]
        return fetch_flag(self._conn, HAS_FOREIGN_KEY, names)
