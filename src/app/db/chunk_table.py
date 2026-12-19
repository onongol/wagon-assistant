import re
from dataclasses import dataclass
from functools import cached_property
from typing import Any

import psycopg
from psycopg import sql

TEXT_CONFIG = "russian"
COLUMNS = {
    "id": sql.SQL("text PRIMARY KEY"),
    "source": sql.SQL("text NOT NULL"),
    "position": sql.SQL("integer NOT NULL"),
    "section": sql.SQL("text NOT NULL"),
    "page": sql.SQL("integer NOT NULL"),
    "page_end": sql.SQL("integer NOT NULL"),
    "clauses": sql.SQL("text[] NOT NULL"),
    "content": sql.SQL("text NOT NULL"),
    "embedding": sql.SQL("halfvec({dimensions}) NOT NULL"),
    "stems": sql.SQL(
        "text[] GENERATED ALWAYS AS "
        "(tsvector_to_array(to_tsvector({config}, content))) STORED"
    ),
}
GENERATED = ("stems",)


@dataclass(frozen=True)
class ChunkTable:
    embedding_model: str

    @cached_property
    def _base(self) -> str:
        model = re.sub(r"[^a-z0-9]+", "_", self.embedding_model.lower())
        return f"docs__{model}"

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
