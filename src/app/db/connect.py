import re

import psycopg
from psycopg import sql

from app.db.config import DatabaseSettings


def connect(settings: DatabaseSettings) -> psycopg.Connection:
    return psycopg.connect(
        host=settings.host,
        port=settings.port,
        user=settings.user,
        password=settings.password.get_secret_value(),
        dbname=settings.db,
        connect_timeout=5,
    )


def _table(embedding_model: str) -> str:
    model = re.sub(r"[^a-z0-9]+", "_", embedding_model.lower())
    return f"docs__{model}"


def table_name(embedding_model: str) -> sql.Identifier:
    return sql.Identifier(_table(embedding_model))


def bm25_index_name(embedding_model: str) -> str:
    return f"{_table(embedding_model)}_bm25"


def prepare_database(settings: DatabaseSettings) -> None:
    with connect(settings) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        conn.execute("CREATE EXTENSION IF NOT EXISTS pg_textsearch")
