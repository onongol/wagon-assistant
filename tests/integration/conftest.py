import uuid

import pytest
from langchain_core.documents import Document
from pgvector import HalfVector
from pgvector.psycopg import register_vector
from psycopg import sql

from app.db.chunk_table import ChunkTable
from app.db.config import DatabaseSettings, get_database_settings
from app.db.connect import connect, prepare_database
from app.indexing.chunk_fields import CONTENT, EMBEDDING, ID

TEST_DB = "wagon_assistant_test_db"


@pytest.fixture(scope="session")
def settings() -> DatabaseSettings:
    """Return settings for the test database, creating it if it is missing.

    Tests never write to the main database: it is only used to create the
    test one. The run fails if the main database is the test database.
    """
    main = get_database_settings()
    if main.db == TEST_DB:
        pytest.fail(f"POSTGRES_DB must not be the test database {TEST_DB}")
    with connect(main) as conn:
        conn.autocommit = True
        exists = conn.execute(
            "SELECT 1 FROM pg_database WHERE datname = %s", (TEST_DB,)
        ).fetchone()
        if not exists:
            conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(TEST_DB)))
    test = main.model_copy(update={"db": TEST_DB})
    prepare_database(test)
    return test


@pytest.fixture
def new_table(settings):
    tables = []

    def create() -> ChunkTable:
        tables.append(ChunkTable(f"test-{uuid.uuid4().hex}"))
        return tables[-1]

    yield create
    with connect(settings) as conn:
        for table in tables:
            table.drop(conn)


@pytest.fixture
def fill_table(settings):
    def fill(
        table: ChunkTable, chunks: list[Document], vectors: list[list[float]]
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
        with connect(settings) as conn:
            register_vector(conn)
            table.drop(conn)
            table.create(conn, dimensions=len(vectors[0]))
            table.insert(conn, rows)
            table.create_indexes(conn)

    return fill
