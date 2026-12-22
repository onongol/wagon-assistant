import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, ToolMessage
from langchain_mcp_adapters.tools import MCPToolArtifact

from app.indexing.chunk_ids import citation_id, make_chunk_id
from app.search.citation_patterns import IDS_GROUP, WRITTEN_GROUP, citation_pattern
from app.search.docs_tool import (
    SEARCH_TOOL,
    FoundSource,
    found_source_of,
    found_sources,
    search_messages,
    structured_content,
)
from app.search.sources import Source

PR_NK = Source(document="ПР НК В.1", page=18, page_end=20)
CV = Source(document="ЦВ-944", page=5, page_end=5)


def make_chunk(source, text, page, page_end):
    return Document(
        id=make_chunk_id(source, text),
        page_content=text,
        metadata={"source": source, "page": page, "page_end": page_end},
    )


def search_message(found, name=SEARCH_TOOL):
    sources = [FoundSource(id=i, **source.model_dump()) for i, source in found.items()]
    return ToolMessage(
        "текст фрагментов",
        tool_call_id="1",
        name=name,
        artifact=MCPToolArtifact(structured_content=structured_content(sources)),
    )


@pytest.mark.parametrize(
    ("page_end", "heading"), [(5, "ЦВ-944, стр. 5"), (6, "ЦВ-944, стр. 5–6")]
)
def test_found_source_of_chunk_is_headed_by_its_id_and_place(page_end, heading):
    chunk = make_chunk("ЦВ-944", "Осмотр", 5, page_end)
    found = found_source_of(chunk)
    assert found == FoundSource(
        id=citation_id(chunk), document="ЦВ-944", page=5, page_end=page_end
    )
    assert found.heading == f"[{citation_id(chunk)}] {heading}"


def test_id_in_heading_reads_back_as_a_cited_id():
    chunk = make_chunk("ЦВ-944", "Осмотр", 5, 6)
    match = citation_pattern(["ЦВ-944"]).search(found_source_of(chunk).heading)
    assert match is not None
    assert match[IDS_GROUP] == citation_id(chunk)
    assert match[WRITTEN_GROUP] is None


def test_sources_come_back_from_what_the_tool_returns():
    chunks = [
        make_chunk("ПР НК В.1", "Осмотр", 18, 20),
        make_chunk("ЦВ-944", "Ремонт", 5, 5),
    ]
    found = [found_source_of(chunk) for chunk in chunks]
    message = ToolMessage(
        "текст",
        tool_call_id="1",
        name=SEARCH_TOOL,
        artifact=MCPToolArtifact(structured_content=structured_content(found)),
    )
    assert found_sources([message]) == {found[0].id: PR_NK, found[1].id: CV}


def test_found_sources_are_keyed_by_id_across_searches():
    messages = [search_message({"aaaaaa": PR_NK}), search_message({"bbbbbb": CV})]
    assert found_sources(messages) == {"aaaaaa": PR_NK, "bbbbbb": CV}


@pytest.mark.parametrize(
    "artifact",
    [None, {}, {"structured_content": None}, {"structured_content": {"result": "x"}}],
)
def test_search_result_without_sources_gives_nothing(artifact):
    message = ToolMessage("текст", tool_call_id="1", name=SEARCH_TOOL)
    message.artifact = artifact
    assert found_sources([message]) == {}


def test_other_tools_are_not_searches():
    other = search_message({"aaaaaa": PR_NK}, name="web_search")
    assert found_sources([other]) == {}
    assert search_messages([other]) == []


def test_search_messages_keep_only_search_results_in_order():
    first, second = search_message({"aaaaaa": PR_NK}), search_message({"bbbbbb": CV})
    messages = [
        AIMessage("думаю"),
        first,
        search_message({}, name="web_search"),
        second,
    ]
    assert search_messages(messages) == [first, second]
