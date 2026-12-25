import asyncio
from types import SimpleNamespace

import pytest
from langchain_core.documents import Document
from mcp.server.fastmcp.exceptions import ToolError

from app.indexing.chunk_ids import citation_id, make_chunk_id
from app.search import mcp_server


def make_chunk(text, page=18, page_end=18):
    return Document(
        id=make_chunk_id("ПР НК В.1", text),
        page_content=text,
        metadata={"source": "ПР НК В.1", "page": page, "page_end": page_end},
    )


@pytest.fixture
def settings(make_settings):
    return make_settings(search_max_distance_docs=0.45)


@pytest.fixture
def world(monkeypatch, settings):
    world = SimpleNamespace(chunks=[], searches=[], db_settings=object())

    def search_documentation(*args, **kwargs):
        world.searches.append((args, kwargs))
        return world.chunks

    monkeypatch.setattr(mcp_server, "get_settings", lambda: settings)
    monkeypatch.setattr(mcp_server, "get_database_settings", lambda: world.db_settings)
    monkeypatch.setattr(mcp_server, "search_documentation", search_documentation)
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
    assert search_docs("колесо") == f"[{citation_id(chunk)}] {place}\nОсмотр"


def test_every_chunk_follows_its_own_heading_in_order(world):
    first, second = make_chunk("первый", 40, 40), make_chunk("второй", 5, 5)
    world.chunks = [first, second]
    assert search_docs("колесо") == (
        f"[{citation_id(first)}] ПР НК В.1, стр. 40\nпервый\n\n"
        f"[{citation_id(second)}] ПР НК В.1, стр. 5\nвторой"
    )


def test_search_gets_the_query_and_settings(world, settings):
    search_docs("ползун")
    assert world.searches == [
        ((settings, world.db_settings, "ползун"), {"document": None})
    ]


@pytest.mark.parametrize(
    ("document", "source"),
    [("ПР НК В.1", "ПР НК В.1"), ("  ПР НК  ", "ПР НК"), ("", None), ("   ", None)],
)
def test_document_limits_the_search_and_blank_means_all(world, document, source):
    search_docs("ползун", document=document)
    [(_, kwargs)] = world.searches
    assert kwargs["document"] == source


def test_sources_of_every_found_chunk_are_returned_as_structured_content(world):
    first, second = make_chunk("первый", 40, 42), make_chunk("второй", 5, 5)
    world.chunks = [first, second]
    result = asyncio.run(mcp_server.mcp.call_tool("search_docs", {"query": "колесо"}))
    document = {"document": "ПР НК В.1"}
    assert result.structuredContent == {
        "sources": [
            {"id": citation_id(first), **document, "page": 40, "page_end": 42},
            {"id": citation_id(second), **document, "page": 5, "page_end": 5},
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
