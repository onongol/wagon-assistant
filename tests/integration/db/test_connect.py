import uuid
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
from psycopg import sql

from app.db.connect import connect, prepare_database

pytestmark = pytest.mark.integration

CALLS = 4


@pytest.fixture
def empty_database(settings):
    name = f"wagon_assistant_test_{uuid.uuid4().hex}"
    with connect(settings) as conn:
        conn.autocommit = True
        conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
    yield settings.model_copy(update={"db": name})
    with connect(settings) as conn:
        conn.autocommit = True
        conn.execute(
            sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(name))
        )


def test_empty_database_is_prepared_by_several_tasks_at_once(empty_database):
    barrier = Barrier(CALLS)

    def prepare(_):
        barrier.wait()
        prepare_database(empty_database)

    with ThreadPoolExecutor(CALLS) as pool:
        list(pool.map(prepare, range(CALLS)))

    with connect(empty_database) as conn:
        extensions = conn.execute("SELECT extname FROM pg_extension").fetchall()
    assert {("vector",), ("pg_textsearch",)} <= set(extensions)
