import psycopg
from psycopg.abc import Params, Query
from psycopg.rows import tuple_row


def fetch_flag(
    conn: psycopg.Connection, query: Query, params: Params | None = None
) -> bool:
    with conn.cursor(row_factory=tuple_row) as cur:
        cur.execute(query, params)
        row = cur.fetchone()
    return bool(row and row[0])
