from dataclasses import dataclass
from functools import cached_property

import psycopg
from psycopg import sql
from psycopg.rows import tuple_row

from app.db.chunk_table import index_base
from app.indexing.chunk_fields import SOURCE

CHUNKS_HASH = "chunks_hash"
CHUNK_COUNT = "chunk_count"
INDEXED_AT = "indexed_at"
COLUMNS = {
    SOURCE: sql.SQL("text PRIMARY KEY"),
    CHUNKS_HASH: sql.SQL("text NOT NULL"),
    CHUNK_COUNT: sql.SQL("integer NOT NULL"),
    INDEXED_AT: sql.SQL("timestamptz NOT NULL DEFAULT now()"),
}

INDEXED = "SELECT {source}, {chunks_hash} FROM {table}"
UPSERT = (
    "INSERT INTO {table} ({source}, {chunks_hash}, {chunk_count}) "
    "VALUES (%(source)s, %(chunks_hash)s, %(chunk_count)s) "
    "ON CONFLICT ({source}) DO UPDATE SET "
    "{chunks_hash} = EXCLUDED.{chunks_hash}, "
    "{chunk_count} = EXCLUDED.{chunk_count}, "
    "{indexed_at} = now()"
)
DELETE = "DELETE FROM {table} WHERE {source} = %(source)s"


@dataclass(frozen=True)
class SourceTable:
    embedding_model: str

    @cached_property
    def name(self) -> sql.Identifier:
        return sql.Identifier(f"{index_base(self.embedding_model)}__sources")

    def _query(self, template: str) -> sql.Composed:
        return sql.SQL(template).format(
            table=self.name,
            source=sql.Identifier(SOURCE),
            chunks_hash=sql.Identifier(CHUNKS_HASH),
            chunk_count=sql.Identifier(CHUNK_COUNT),
            indexed_at=sql.Identifier(INDEXED_AT),
        )

    def exists(self, conn: psycopg.Connection) -> bool:
        row = conn.execute(
            "SELECT to_regclass(%s) IS NOT NULL", [self.name.as_string(conn)]
        ).fetchone()
        return bool(row and row[0])

    def drop(self, conn: psycopg.Connection) -> None:
        conn.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(self.name))

    def create(self, conn: psycopg.Connection) -> None:
        columns = sql.SQL(", ").join(
            sql.SQL("{} {}").format(sql.Identifier(column), definition)
            for column, definition in COLUMNS.items()
        )
        conn.execute(sql.SQL("CREATE TABLE {} ({})").format(self.name, columns))

    def indexed(self, conn: psycopg.Connection) -> dict[str, str]:
        with conn.cursor(row_factory=tuple_row) as cur:
            cur.execute(self._query(INDEXED))
            return dict(cur.fetchall())

    def upsert(
        self,
        conn: psycopg.Connection,
        source: str,
        chunks_hash: str,
        chunk_count: int,
    ) -> None:
        conn.execute(
            self._query(UPSERT),
            {"source": source, "chunks_hash": chunks_hash, "chunk_count": chunk_count},
        )

    def delete(self, conn: psycopg.Connection, source: str) -> None:
        conn.execute(self._query(DELETE), {"source": source})
