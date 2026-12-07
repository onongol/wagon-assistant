import uuid

import psycopg
import pytest
from langchain_core.documents import Document
from psycopg import sql

from app.db_connect import connect, table_name
from app.ingest.db_save import save_chunk
from app.text_search import search_by_text

pytestmark = pytest.mark.integration

TEXTS = {
    "wheels": "Осмотр колёсных пар: колёсная пара бракуется при трещине оси.",
    "coupler": "Ломик проходит в зазор между сцепленными автосцепками.",
    "brakes": "Тормозная колодка изношена, колёсная пара исправна.",
}


@pytest.fixture
def new_model(settings):
    names = []

    def create():
        names.append(f"test-{uuid.uuid4().hex}")
        return names[-1]

    yield create
    with connect(settings) as conn:
        for name in names:
            conn.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(table_name(name)))


@pytest.fixture
def model(settings, new_model):
    name = new_model()
    chunks = [make_chunk(chunk_id, text) for chunk_id, text in TEXTS.items()]
    save_chunk(settings, name, chunks, [[1.0, 0.0]] * len(chunks))
    return name


def make_chunk(chunk_id, text):
    return Document(
        id=chunk_id,
        page_content=text,
        metadata={
            "source": "ПР НК В.1",
            "section": "Раздел 2 / Осмотр",
            "page": 3,
            "page_end": 4,
        },
    )


def ids(chunks):
    return [chunk.id for chunk in chunks]


def test_other_word_forms_match_and_frequent_word_ranks_first(settings, model):
    found = search_by_text(settings, model, "колесные пары")
    assert ids(found) == ["wheels", "brakes"]


@pytest.mark.parametrize("query", ["самолёт", "и в на", ""])
def test_query_without_known_words_finds_nothing(settings, model, query):
    assert search_by_text(settings, model, query) == []


def test_limit_cuts_the_list(settings, model):
    found = search_by_text(settings, model, "колёсная пара", limit=1)
    assert ids(found) == ["wheels"]


def test_found_chunk_keeps_text_and_citation_fields(settings, model):
    [chunk] = search_by_text(settings, model, "автосцепка")
    assert chunk.id == "coupler"
    assert chunk.page_content == TEXTS["coupler"]
    assert chunk.metadata.pop("score") > 0
    assert chunk.metadata == {
        "source": "ПР НК В.1",
        "section": "Раздел 2 / Осмотр",
        "page": 3,
        "page_end": 4,
    }


def test_only_the_requested_model_is_searched(settings, model, new_model):
    other = new_model()
    save_chunk(settings, other, [make_chunk("other", "Автосцепка")], [[1.0, 0.0]])
    assert ids(search_by_text(settings, other, "автосцепка")) == ["other"]
    assert "other" not in ids(search_by_text(settings, model, "автосцепка"))


def test_missing_table_raises(settings):
    with pytest.raises(psycopg.errors.UndefinedTable):
        search_by_text(settings, f"test-{uuid.uuid4().hex}", "автосцепка")
