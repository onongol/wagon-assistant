from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from app.db.chunk_table import ChunkTable
from app.search import docs

VECTOR = [1.0, 2.0]
DB_SETTINGS = object()
CONN = object()


@pytest.fixture
def settings(make_settings):
    return make_settings(search_max_distance_docs=0.45)


@pytest.fixture
def world(monkeypatch):
    world = SimpleNamespace(queries=[], searches=[], embedded_with=[], connected=[])

    def embed_query(text):
        world.queries.append(text)
        return VECTOR

    def get_embeddings(settings):
        world.embedded_with.append(settings)
        return SimpleNamespace(embed_query=embed_query)

    def hybrid_search(*args, **kwargs):
        world.searches.append((args, kwargs))
        return ["chunk"]

    def connect_read_only(db_settings):
        world.connected.append(db_settings)
        return nullcontext(CONN)

    monkeypatch.setattr(docs, "get_embeddings", get_embeddings)
    monkeypatch.setattr(docs, "hybrid_search", hybrid_search)
    monkeypatch.setattr(docs, "connect_read_only", connect_read_only)
    return world


def test_search_uses_the_query_vector_model_and_threshold(world, settings):
    chunks = docs.search_documentation(settings, DB_SETTINGS, "ползун")

    assert chunks == ["chunk"]
    assert world.embedded_with == [settings]
    assert world.queries == ["ползун"]
    assert world.connected == [DB_SETTINGS]
    assert world.searches == [
        (
            (CONN, ChunkTable(settings.embedding_model), "ползун", VECTOR),
            {
                "limit": docs.DOCS_LIMIT,
                "max_distance": 0.45,
                "source": None,
            },
        )
    ]


def test_document_and_limit_are_passed_on(world, settings):
    docs.search_documentation(
        settings, DB_SETTINGS, "ползун", document="ПР НК В.1", limit=20
    )

    [(_, kwargs)] = world.searches
    assert (kwargs["source"], kwargs["limit"]) == ("ПР НК В.1", 20)
