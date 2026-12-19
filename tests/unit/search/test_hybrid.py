from types import SimpleNamespace

import pytest
from langchain_core.documents import Document

from app.db.chunk_table import ChunkTable
from app.search import hybrid as module
from app.search.hybrid import (
    CANDIDATES,
    MIN_MATCH,
    find_clause_number,
    hybrid_search,
    pin_first,
)

SETTINGS = object()
TABLE = ChunkTable("embedding-model")
QUERY = "трещина колёсной пары"
VECTOR = [1.0, 0.0]


def chunk(chunk_id, **metadata):
    return Document(id=chunk_id, page_content=f"текст {chunk_id}", metadata=metadata)


def ids(chunks):
    return [doc.id for doc in chunks]


@pytest.fixture
def world(monkeypatch):
    world = SimpleNamespace(
        by_clause=[], by_vector=[], by_text=[], calls=[], sources={}
    )

    def search_by_clause(settings, table, clause, *, limit, source):
        world.calls.append(("clause", settings, table, clause, limit))
        world.sources["clause"] = source
        return world.by_clause

    def search_by_vector(settings, table, vector, *, limit, max_distance, source):
        world.calls.append(("vector", settings, table, vector, limit))
        world.max_distance = max_distance
        world.sources["vector"] = source
        return world.by_vector

    def search_by_text(settings, table, query, *, limit, min_match, source):
        world.calls.append(("text", settings, table, query, limit, min_match))
        world.sources["text"] = source
        return world.by_text

    monkeypatch.setattr(module, "search_by_clause", search_by_clause)
    monkeypatch.setattr(module, "search_by_vector", search_by_vector)
    monkeypatch.setattr(module, "search_by_text", search_by_text)
    return world


def test_both_searches_get_the_query_candidates_and_filters(world):
    hybrid_search(SETTINGS, TABLE, QUERY, VECTOR, max_distance=0.45)
    assert world.calls == [
        ("vector", SETTINGS, TABLE, VECTOR, CANDIDATES),
        ("text", SETTINGS, TABLE, QUERY, CANDIDATES, MIN_MATCH),
    ]
    assert world.max_distance == 0.45


@pytest.mark.parametrize("source", [None, "ПР НК"])
def test_every_search_gets_the_document_filter(world, source):
    hybrid_search(SETTINGS, TABLE, "пункт 4.5", VECTOR, source=source)
    assert world.sources == {"clause": source, "vector": source, "text": source}


def test_exact_word_match_is_found_when_vectors_are_too_far(world):
    world.by_vector = []
    world.by_text = [chunk("exact", match=1.0)]
    assert ids(hybrid_search(SETTINGS, TABLE, QUERY, VECTOR, max_distance=0.1)) == [
        "exact"
    ]


def test_clause_named_in_query_is_searched_with_the_limit(world):
    hybrid_search(SETTINGS, TABLE, "Что требует п. 2.8.3?", VECTOR, limit=3)
    assert world.calls[0] == ("clause", SETTINGS, TABLE, "2.8.3", 3)


def test_clause_chunks_come_before_hybrid_ones(world):
    world.by_clause = [chunk("clause")]
    world.by_text = [chunk("text")]
    found = hybrid_search(SETTINGS, TABLE, "пункт 2.8.3", VECTOR)
    assert ids(found) == ["clause", "text"]


def test_clause_chunks_of_the_better_ranked_document_come_first(world):
    world.by_clause = [
        chunk("808:1", source="808"),
        chunk("808:2", source="808"),
        chunk("pr:1", source="ПР НК"),
    ]
    world.by_text = [chunk("pr:9", source="ПР НК"), chunk("808:9", source="808")]
    found = hybrid_search(SETTINGS, TABLE, "пункт 4.5", VECTOR, limit=3)
    assert ids(found) == ["pr:1", "808:1", "808:2"]


def test_sources_go_in_order_of_their_first_ranked_chunk():
    chunks = [
        chunk("a:1", source="a"),
        chunk("b:1", source="b"),
        chunk("c:1", source="c"),
    ]
    ranked = [chunk("c:9", source="c"), chunk("a:9", source="a")]
    assert ids(module.order_sources_by_rank(chunks, ranked)) == ["c:1", "a:1", "b:1"]


def test_chunks_of_one_source_keep_their_order():
    chunks = [
        chunk("a:2", source="a"),
        chunk("b:1", source="b"),
        chunk("a:5", source="a"),
    ]
    ranked = [chunk("a:9", source="a"), chunk("b:9", source="b")]
    assert ids(module.order_sources_by_rank(chunks, ranked)) == ["a:2", "a:5", "b:1"]


def test_sources_missing_from_ranking_keep_their_order_at_the_end():
    chunks = [chunk("x:1", source="x"), chunk("y:1", source="y")]
    assert ids(module.order_sources_by_rank(chunks, [])) == ["x:1", "y:1"]


def test_pinned_go_first_without_repeats():
    pinned = [chunk("a"), chunk("b")]
    ranked = [chunk("b"), chunk("c"), chunk("a"), chunk("d")]
    assert ids(pin_first(pinned, ranked, limit=5)) == ["a", "b", "c", "d"]


def test_pin_first_keeps_the_limit():
    pinned = [chunk("a"), chunk("b")]
    ranked = [chunk("c"), chunk("d")]
    assert ids(pin_first(pinned, ranked, limit=3)) == ["a", "b", "c"]
    assert ids(pin_first(pinned, ranked, limit=1)) == ["a"]


def test_nothing_pinned_leaves_ranking_as_is():
    ranked = [chunk("c"), chunk("d")]
    assert ids(pin_first([], ranked, limit=5)) == ["c", "d"]


@pytest.mark.parametrize(
    ("query", "clause"),
    [
        ("Что требует пункт 2.8.3 Инструкции 808?", "2.8.3"),
        ("Что нужно сделать по пункту 3.8.2.3?", "3.8.2.3"),
        ("Что установлено пунктом 4.5 Положения?", "4.5"),
        ("Пункт 4.5", "4.5"),
        ("см. п. 6.6.5.", "6.6.5"),
        ("по пп.3.1", "3.1"),
        ("требования п 6.6.5", "6.6.5"),
        ("по пп 3.1", "3.1"),
        ("П 2.8.3", "2.8.3"),
    ],
)
def test_clause_number_after_clause_word_is_found(query, clause):
    assert find_clause_number(query) == clause


@pytest.mark.parametrize(
    "query",
    [
        "Что требует 2.8.3?",
        "таблица 3.9 по ГОСТ 2.105",
        "пункт 4",
        "трещина от 01.01.2013",
        "трещина колёсной пары",
        "6.6.5",
        "толщина 1.5 мм",
        "суп 2.8.3",
    ],
)
def test_no_clause_number_without_clause_word_or_dot(query):
    assert find_clause_number(query) is None
