import uuid

import psycopg
import pytest
from langchain_core.documents import Document
from psycopg import sql

from app.db.connect import connect, table_name
from app.ingest.db_save import save_chunk

pytestmark = pytest.mark.integration


@pytest.fixture
def model(settings):
    name = f"test-{uuid.uuid4().hex}"
    yield name
    with connect(settings) as conn:
        conn.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(table_name(name)))


def make_chunk(number, text="текст"):
    return Document(
        id=f"ПР НК В.1:{number}",
        page_content=text,
        metadata={
            "source": "ПР НК В.1",
            "position": number,
            "section": "Раздел 2 / Осмотр",
            "page": 3,
            "page_end": 4,
            "clauses": ["3.2.1", "3.2.2"],
        },
    )


def read_rows(settings, model):
    query = sql.SQL(
        "SELECT id, source, position, section, page, page_end, clauses, content, "
        "embedding::text FROM {} ORDER BY id"
    ).format(table_name(model))
    with connect(settings) as conn:
        return conn.execute(query).fetchall()


def test_first_save_stores_every_field(settings, model):
    save_chunk(settings, model, [make_chunk(7, "Осмотр колёсных пар")], [[1.0, 2.5]])
    assert read_rows(settings, model) == [
        (
            "ПР НК В.1:7",
            "ПР НК В.1",
            7,
            "Раздел 2 / Осмотр",
            3,
            4,
            ["3.2.1", "3.2.2"],
            "Осмотр колёсных пар",
            "[1,2.5]",
        )
    ]


@pytest.mark.parametrize(
    ("method", "option"),
    [("hnsw", "halfvec_cosine_ops"), ("bm25", "russian"), ("gin", "clauses")],
)
def test_save_creates_search_index(settings, model, method, option):
    save_chunk(settings, model, [make_chunk(0)], [[1.0, 0.0]])
    with connect(settings) as conn:
        indexes = conn.execute(
            "SELECT pg_get_indexdef(indexrelid) FROM pg_index "
            "WHERE indrelid = %s::regclass",
            (table_name(model).as_string(conn),),
        ).fetchall()
    assert any(
        f"USING {method}" in indexdef and option in indexdef for (indexdef,) in indexes
    )


def test_second_save_replaces_rows_and_vector_size(settings, model):
    save_chunk(settings, model, [make_chunk(0), make_chunk(1)], [[1.0, 0.0]] * 2)
    save_chunk(settings, model, [make_chunk(2)], [[1.0, 0.0, 0.0]])
    rows = read_rows(settings, model)
    assert [(row[0], row[-1]) for row in rows] == [("ПР НК В.1:2", "[1,0,0]")]


def test_failed_save_keeps_previous_rows(settings, model):
    save_chunk(settings, model, [make_chunk(0)], [[1.0, 0.0]])
    before = read_rows(settings, model)
    with pytest.raises(psycopg.errors.UniqueViolation):
        save_chunk(settings, model, [make_chunk(1), make_chunk(1)], [[0.0, 1.0]] * 2)
    assert read_rows(settings, model) == before


@pytest.mark.parametrize("chunks", [[], [make_chunk(1)]], ids=["empty", "no-vectors"])
def test_invalid_input_keeps_previous_rows(settings, model, chunks):
    save_chunk(settings, model, [make_chunk(0)], [[1.0, 0.0]])
    before = read_rows(settings, model)
    with pytest.raises(ValueError):
        save_chunk(settings, model, chunks, [])
    assert read_rows(settings, model) == before


def test_other_model_is_not_affected(settings, model):
    other = f"{model}-other"
    try:
        save_chunk(settings, model, [make_chunk(0)], [[1.0, 0.0]])
        save_chunk(settings, other, [make_chunk(1)], [[1.0, 0.0]])
        assert [row[0] for row in read_rows(settings, model)] == ["ПР НК В.1:0"]
    finally:
        with connect(settings) as conn:
            conn.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(table_name(other)))
