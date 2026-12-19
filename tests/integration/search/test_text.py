import uuid

import psycopg
import pytest
from langchain_core.documents import Document

from app.db.chunk_table import ChunkTable
from app.ingest.db_save import save_chunks
from app.search.text import search_by_text

pytestmark = pytest.mark.integration

INDEX_ROWS = 5000

TEXTS = {
    "wheels": "Осмотр колёсных пар: колёсная пара бракуется при трещине оси.",
    "coupler": "Ломик проходит в зазор между сцепленными автосцепками.",
    "brakes": "Тормозная колодка изношена, колёсная пара исправна.",
}


@pytest.fixture
def table(settings, new_table):
    table = new_table()
    chunks = [make_chunk(chunk_id, text) for chunk_id, text in TEXTS.items()]
    save_chunks(settings, table, chunks, [[1.0, 0.0]] * len(chunks))
    return table


def make_chunk(chunk_id, text, source="ПР НК В.1"):
    return Document(
        id=chunk_id,
        page_content=text,
        metadata={
            "source": source,
            "section": "Раздел 2 / Осмотр",
            "page": 3,
            "page_end": 4,
            "position": 0,
            "clauses": [],
        },
    )


def ids(chunks):
    return [chunk.id for chunk in chunks]


def test_other_word_forms_match_and_frequent_word_ranks_first(settings, table):
    found = search_by_text(settings, table, "колесные пары")
    assert ids(found) == ["wheels", "brakes"]


@pytest.mark.parametrize("query", ["самолёт", "и в на", ""])
def test_query_without_known_words_finds_nothing(settings, table, query):
    assert search_by_text(settings, table, query) == []


def test_limit_cuts_the_list(settings, table):
    found = search_by_text(settings, table, "колёсная пара", limit=1)
    assert ids(found) == ["wheels"]


def test_match_is_the_share_of_query_stems_in_the_chunk(settings, table):
    found = search_by_text(settings, table, "трещина колёсной пары")
    assert [(chunk.id, chunk.metadata["match"]) for chunk in found] == [
        ("wheels", 1.0),
        ("brakes", pytest.approx(2 / 3)),
    ]


def test_min_match_drops_chunks_before_the_limit(settings, new_table):
    table = new_table()
    texts = {
        "partial": "Ползун колеса. Ползун колеса. Ползун на поверхности колеса.",
        "full": "Ползун колеса обнаружен при осмотре вагона в парке прибытия, "
        "тормоз проверен.",
        "brake1": "Тормоз отпущен.",
        "brake2": "Тормоз проверен.",
        "brake3": "Тормоз исправен.",
    }
    chunks = [make_chunk(chunk_id, text) for chunk_id, text in texts.items()]
    save_chunks(settings, table, chunks, [[1.0, 0.0]] * len(chunks))
    query = "ползун колеса тормоз"
    assert ids(search_by_text(settings, table, query, limit=1)) == ["partial"]
    assert ids(search_by_text(settings, table, query, limit=1, min_match=0.9)) == [
        "full"
    ]


def test_found_chunk_keeps_text_and_citation_fields(settings, table):
    [chunk] = search_by_text(settings, table, "автосцепка")
    assert chunk.id == "coupler"
    assert chunk.page_content == TEXTS["coupler"]
    assert chunk.metadata.pop("score") > 0
    assert chunk.metadata.pop("match") == 1.0
    assert chunk.metadata == {
        "source": "ПР НК В.1",
        "section": "Раздел 2 / Осмотр",
        "page": 3,
        "page_end": 4,
    }


def test_only_the_requested_model_is_searched(settings, table, new_table):
    other = new_table()
    save_chunks(settings, other, [make_chunk("other", "Автосцепка")], [[1.0, 0.0]])
    assert ids(search_by_text(settings, other, "автосцепка")) == ["other"]
    assert "other" not in ids(search_by_text(settings, table, "автосцепка"))


def test_missing_table_raises(settings):
    with pytest.raises(psycopg.errors.UndefinedTable):
        search_by_text(settings, ChunkTable(f"test-{uuid.uuid4().hex}"), "автосцепка")


@pytest.mark.parametrize("source", ["Инструкция № 808", "инструкция", "808"])
def test_source_keeps_only_documents_whose_name_contains_it(
    settings, new_table, source
):
    table = new_table()
    chunks = [
        make_chunk("pr", "Автосцепка осмотрена."),
        make_chunk("i808", "Автосцепка заменена.", "Инструкция № 808-2022 ПКБ ЦВ"),
    ]
    save_chunks(settings, table, chunks, [[1.0, 0.0]] * len(chunks))
    found = search_by_text(settings, table, "автосцепка", source=source)
    assert ids(found) == ["i808"]


def test_unknown_source_finds_nothing(settings, table):
    assert search_by_text(settings, table, "автосцепка", source="ГОСТ") == []


def test_source_finds_weaker_chunks_past_the_index_candidates(settings, new_table):
    table = new_table()
    strong = [
        make_chunk(f"strong-{i}", "Автосцепка. Автосцепка. Автосцепка.")
        for i in range(INDEX_ROWS)
    ]
    weak = [
        make_chunk(f"weak-{i}", f"Осмотр вагона {i}, автосцепка и тормоз.", "808")
        for i in range(3)
    ]
    chunks = strong + weak
    save_chunks(settings, table, chunks, [[1.0, 0.0]] * len(chunks))
    found = search_by_text(settings, table, "автосцепка", limit=5, source="808")
    assert sorted(ids(found)) == ["weak-0", "weak-1", "weak-2"]
