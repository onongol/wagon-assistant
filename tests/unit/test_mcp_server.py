import asyncio
from types import SimpleNamespace

import pytest
from langchain_core.documents import Document
from mcp.server.fastmcp.exceptions import ToolError

from app import mcp_server

VECTOR = [1.0, 2.0]


def make_chunk(text, page=18, page_end=18):
    return Document(
        page_content=text,
        metadata={"source": "ПР НК В.1", "page": page, "page_end": page_end},
    )


@pytest.fixture
def settings(make_settings):
    return make_settings(search_max_distance_docs=0.45)


@pytest.fixture
def world(monkeypatch, settings):
    world = SimpleNamespace(chunks=[], queries=[], searches=[], db_settings=object())

    def embed_query(text):
        world.queries.append(text)
        return VECTOR

    def hybrid_search(*args, **kwargs):
        world.searches.append((args, kwargs))
        return world.chunks

    embeddings = SimpleNamespace(embed_query=embed_query)
    monkeypatch.setattr(mcp_server, "get_settings", lambda: settings)
    monkeypatch.setattr(mcp_server, "get_database_settings", lambda: world.db_settings)
    monkeypatch.setattr(mcp_server, "get_embeddings", lambda settings: embeddings)
    monkeypatch.setattr(mcp_server, "hybrid_search", hybrid_search)
    return world


def search_docs(query):
    content, _ = asyncio.run(mcp_server.mcp.call_tool("search_docs", {"query": query}))
    [block] = content
    return block.text


@pytest.mark.parametrize(
    ("page_end", "reference"),
    [(18, "[ПР НК В.1, стр. 18]"), (20, "[ПР НК В.1, стр. 18–20]")],
)
def test_reference_shows_the_page_or_page_range(world, page_end, reference):
    world.chunks = [make_chunk("Осмотр", page_end=page_end)]
    assert search_docs("колесо") == f"{reference}\nОсмотр"


def test_every_chunk_follows_its_own_reference_in_order(world):
    world.chunks = [make_chunk("первый", 40, 40), make_chunk("второй", 5, 5)]
    assert search_docs("колесо") == (
        "[ПР НК В.1, стр. 40]\nпервый\n\n[ПР НК В.1, стр. 5]\nвторой"
    )


def test_search_uses_the_query_text_vector_and_settings(world, settings):
    search_docs("ползун")
    assert world.queries == ["ползун"]
    assert world.searches == [
        (
            (world.db_settings, settings.embedding_model, "ползун", VECTOR),
            {"max_distance": 0.45},
        )
    ]


def test_nothing_found_is_reported(world):
    assert search_docs("погода") == mcp_server.NOTHING_FOUND


def test_model_sees_descriptions_and_empty_query_is_rejected(world):
    [tool] = asyncio.run(mcp_server.mcp.list_tools())
    assert tool.name == "search_docs"
    assert tool.description == mcp_server.SEARCH_DOCS
    query = tool.inputSchema["properties"]["query"]
    assert query["description"] == mcp_server.SEARCH_DOCS_QUERY
    with pytest.raises(ToolError):
        search_docs("")
    assert world.searches == []
