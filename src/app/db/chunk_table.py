import re
from dataclasses import dataclass
from functools import cached_property
from typing import Any

import psycopg
from psycopg import sql

from app.indexing.chunk_fields import (
    CLAUSES,
    CONTENT,
    EMBEDDING,
    ID,
    PAGE,
    PAGE_END,
    POSITION,
    SECTION,
    SOURCE,
)

TEXT_CONFIG = "russian"
STEMS = "stems"
COLUMNS = {
    ID: sql.SQL("text PRIMARY KEY"),
    SOURCE: sql.SQL("text NOT NULL"),
    POSITION: sql.SQL("integer NOT NULL"),
    SECTION: sql.SQL("text NOT NULL"),
    PAGE: sql.SQL("integer NOT NULL"),
    PAGE_END: sql.SQL("integer NOT NULL"),
    CLAUSES: sql.SQL("text[] NOT NULL"),
    CONTENT: sql.SQL("text NOT NULL"),
    EMBEDDING: sql.SQL("halfvec({dimensions}) NOT NULL"),
    STEMS: sql.SQL(
        "text[] GENERATED ALWAYS AS "
        "(tsvector_to_array(to_tsvector({config}, content))) STORED"
    ),
}
GENERATED = (STEMS,)


def index_base(embedding_model: str) -> str:
    model = re.sub(r"[^a-z0-9]+", "_", embedding_model.lower())
    return f"docs__{model}"


@dataclass(frozen=True)
class ChunkTable:
    embedding_model: str

    @cached_property
    def _base(self) -> str:
        return index_base(self.embedding_model)

    @cached_property
    def name(self) -> sql.Identifier:
        return sql.Identifier(self._base)

    @cached_property
    def bm25_index(self) -> str:
        return f"{self._base}_bm25"

    def drop(self, conn: psycopg.Connection) -> None:
        conn.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(self.name))

    def create(self, conn: psycopg.Connection, dimensions: int) -> None:
        columns = sql.SQL(", ").join(
            sql.SQL("{} {}").format(
                sql.Identifier(column),
                definition.format(
                    dimensions=sql.Literal(int(dimensions)),
                    config=sql.Literal(TEXT_CONFIG),
                ),
            )
            for column, definition in COLUMNS.items()
        )
        conn.execute(sql.SQL("CREATE TABLE {} ({})").format(self.name, columns))

    def insert(self, conn: psycopg.Connection, rows: list[dict[str, Any]]) -> None:
        written = [column for column in COLUMNS if column not in GENERATED]
        query = sql.SQL("INSERT INTO {} ({}) VALUES ({})").format(
            self.name,
            sql.SQL(", ").join(map(sql.Identifier, written)),
            sql.SQL(", ").join(map(sql.Placeholder, written)),
        )
        with conn.cursor() as cur:
            cur.executemany(query, rows)

    def create_indexes(self, conn: psycopg.Connection) -> None:
        conn.execute(
            sql.SQL(
                "CREATE INDEX ON {} USING hnsw (embedding halfvec_cosine_ops)"
            ).format(self.name)
        )
        conn.execute(
            sql.SQL(
                "CREATE INDEX {} ON {} USING bm25 (content) WITH (text_config = {})"
            ).format(
                sql.Identifier(self.bm25_index), self.name, sql.Literal(TEXT_CONFIG)
            )
        )
        conn.execute(
            sql.SQL("CREATE INDEX ON {} USING gin (clauses)").format(self.name)
        )
