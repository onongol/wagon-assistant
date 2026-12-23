import psycopg

from app.db.config import DatabaseSettings

PREPARE_LOCK = "SELECT pg_advisory_xact_lock(hashtextextended('prepare_database', 0))"


def connect(settings: DatabaseSettings) -> psycopg.Connection:
    return psycopg.connect(
        host=settings.host,
        port=settings.port,
        user=settings.user,
        password=settings.password.get_secret_value(),
        dbname=settings.db,
        connect_timeout=5,
    )


def prepare_database(settings: DatabaseSettings) -> None:
    with connect(settings) as conn:
        conn.execute(PREPARE_LOCK)
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        conn.execute("CREATE EXTENSION IF NOT EXISTS pg_textsearch")
