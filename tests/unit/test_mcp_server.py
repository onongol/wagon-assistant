import asyncio
from types import SimpleNamespace

import pytest
from langchain_core.documents import Document
from mcp.server.fastmcp.exceptions import ToolError

from app import mcp_server
from app.search.sources import chunk_id

VECTOR = [1.0, 2.0]


def make_chunk(text, page=18, page_end=18):
    return Document(
        id=text,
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


def search_docs(query, **arguments):
    result = asyncio.run(
        mcp_server.mcp.call_tool("search_docs", {"query": query, **arguments})
    )
    [block] = result.content
    return block.text


@pytest.mark.parametrize(
    ("page_end", "place"),
    [(18, "ПР НК В.1, стр. 18"), (20, "ПР НК В.1, стр. 18–20")],
)
def test_chunk_is_headed_by_its_id_document_and_pages(world, page_end, place):
    chunk = make_chunk("Осмотр", page_end=page_end)
    world.chunks = [chunk]
    assert search_docs("колесо") == f"[{chunk_id(chunk)}] {place}\nОсмотр"


def test_every_chunk_follows_its_own_heading_in_order(world):
    first, second = make_chunk("первый", 40, 40), make_chunk("второй", 5, 5)
    world.chunks = [first, second]
    assert search_docs("колесо") == (
        f"[{chunk_id(first)}] ПР НК В.1, стр. 40\nпервый\n\n"
        f"[{chunk_id(second)}] ПР НК В.1, стр. 5\nвторой"
    )


def test_search_uses_the_query_text_vector_and_settings(world, settings):
    search_docs("ползун")
    assert world.queries == ["ползун"]
    assert world.searches == [
        (
            (),
            {
                "settings": world.db_settings,
                "embedding_model": settings.embedding_model,
                "query": "ползун",
                "vector": VECTOR,
                "max_distance": 0.45,
                "source": None,
            },
        )
    ]


@pytest.mark.parametrize(
    ("document", "source"),
    [("ПР НК В.1", "ПР НК В.1"), ("  ПР НК  ", "ПР НК"), ("", None), ("   ", None)],
)
def test_document_limits_the_search_and_blank_means_all(world, document, source):
    search_docs("ползун", document=document)
    [(_, kwargs)] = world.searches
    assert kwargs["source"] == source


def test_sources_of_every_found_chunk_are_returned_as_structured_content(world):
    first, second = make_chunk("первый", 40, 42), make_chunk("второй", 5, 5)
    world.chunks = [first, second]
    result = asyncio.run(mcp_server.mcp.call_tool("search_docs", {"query": "колесо"}))
    document = {"document": "ПР НК В.1"}
    assert result.structuredContent == {
        "sources": [
            {
                "id": chunk_id(first),
                **document,
                "page": 40,
                "page_end": 42,
                "text": "первый",
            },
            {
                "id": chunk_id(second),
                **document,
                "page": 5,
                "page_end": 5,
                "text": "второй",
            },
        ]
    }


def test_nothing_found_gives_no_sources(world):
    result = asyncio.run(mcp_server.mcp.call_tool("search_docs", {"query": "погода"}))
    assert result.structuredContent == {"sources": []}


def test_nothing_found_is_reported(world):
    assert search_docs("погода") == mcp_server.NOTHING_FOUND


def test_render_names_the_document_when_nothing_is_found_in_it():
    assert mcp_server.render_docs_result([], [], "ПР НК") == (
        mcp_server.NOTHING_FOUND_IN_DOCUMENT.format(document="ПР НК")
    )


def test_render_reports_nothing_found_without_document():
    assert mcp_server.render_docs_result([], [], None) == mcp_server.NOTHING_FOUND


def test_model_sees_descriptions_and_empty_query_is_rejected(world):
    [tool] = asyncio.run(mcp_server.mcp.list_tools())
    assert tool.name == "search_docs"
    assert tool.description == mcp_server.SEARCH_DOCS
    query = tool.inputSchema["properties"]["query"]
    assert query["description"] == mcp_server.SEARCH_DOCS_QUERY
    document = tool.inputSchema["properties"]["document"]
    assert document["description"] == mcp_server.SEARCH_DOCS_DOCUMENT
    assert tool.inputSchema["required"] == ["query"]
    with pytest.raises(ToolError):
        search_docs("")
    assert world.searches == []
