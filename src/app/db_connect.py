import re

import psycopg
from psycopg import sql

from app.db_config import DatabaseSettings


def connect(settings: DatabaseSettings) -> psycopg.Connection:
    return psycopg.connect(
        host=settings.host,
        port=settings.port,
        user=settings.user,
        password=settings.password.get_secret_value(),
        dbname=settings.db,
        connect_timeout=5,
    )


def table_name(embedding_model: str) -> sql.Identifier:
    model = re.sub(r"[^a-z0-9]+", "_", embedding_model.lower())
    return sql.Identifier(f"docs__{model}")


def prepare_database(settings: DatabaseSettings) -> None:
    with connect(settings) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
