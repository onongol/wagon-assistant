from typing import Any

import psycopg
from langchain_core.documents import Document
from psycopg import sql
from psycopg.rows import dict_row

from app.db.chunk_table import COLUMNS, STEMS
from app.db.config import DatabaseSettings
from app.db.connect import connect
from app.indexing.chunk_fields import CLAUSES, CONTENT, EMBEDDING, ID, POSITION

type ReadConnection = psycopg.Connection[dict[str, Any]]

NOT_READ = (POSITION, CLAUSES, EMBEDDING, STEMS)
READ_COLUMNS = sql.SQL(", ").join(
    sql.Identifier(column) for column in COLUMNS if column not in NOT_READ
)
SOURCE_FILTER = sql.SQL(
    "(%(source)s::text IS NULL OR strpos(lower(source), lower(%(source)s)) > 0)"
)


def connect_read_only(settings: DatabaseSettings) -> ReadConnection:
    conn = connect(settings)
    conn.read_only = True
    conn.row_factory = dict_row
    return conn


def to_documents(rows: list[dict[str, Any]]) -> list[Document]:
    return [
        Document(
            id=row[ID],
            page_content=row[CONTENT],
            metadata={k: v for k, v in row.items() if k not in (ID, CONTENT)},
        )
        for row in rows
    ]
