import pytest
from langchain_core.documents import Document
from langchain_core.messages import ToolMessage

from app.indexing.chunk_ids import chunk_id, chunk_key
from app.search.sources import FoundSource, Source, found_source_of, found_sources

PR_NK = Source(document="ПР НК В.1", page=18, page_end=20)
CV = Source(document="ЦВ-944", page=5, page_end=5)
FOUND = {"aaaaaa": PR_NK, "bbbbbb": CV, "cccccc": CV}
CV_ID = chunk_key("ЦВ-944", "Осмотр")


def search_result(found=FOUND, name="search_docs"):
    sources = [
        FoundSource(id=i, **source.model_dump()).model_dump()
        for i, source in found.items()
    ]
    return ToolMessage(
        "текст фрагментов",
        tool_call_id="1",
        name=name,
        artifact={"structured_content": {"sources": sources}},
    )


@pytest.mark.parametrize(
    ("page_end", "heading"), [(5, "ЦВ-944, стр. 5"), (6, "ЦВ-944, стр. 5–6")]
)
def test_found_source_of_chunk_is_headed_by_its_id_and_place(page_end, heading):
    chunk = Document(
        id=CV_ID,
        page_content="Осмотр",
        metadata={"source": "ЦВ-944", "page": 5, "page_end": page_end},
    )
    found = found_source_of(chunk)
    assert found == FoundSource(
        id=chunk_id(chunk), document="ЦВ-944", page=5, page_end=page_end
    )
    assert found.heading == f"[{chunk_id(chunk)}] {heading}"


def test_found_sources_read_back_what_found_source_of_gives():
    chunk = Document(
        id=CV_ID,
        page_content="Осмотр",
        metadata={"source": "ЦВ-944", "page": 5, "page_end": 5},
    )
    found = found_source_of(chunk)
    message = ToolMessage(
        "текст",
        tool_call_id="1",
        name="search_docs",
        artifact={"structured_content": {"sources": [found.model_dump()]}},
    )
    assert found_sources([message]) == {found.id: CV}


def test_found_sources_are_keyed_by_id_across_searches():
    messages = [search_result({"aaaaaa": PR_NK}), search_result({"bbbbbb": CV})]
    assert found_sources(messages) == {"aaaaaa": PR_NK, "bbbbbb": CV}


@pytest.mark.parametrize(
    "artifact",
    [None, {}, {"structured_content": None}, {"structured_content": {"result": "x"}}],
)
def test_search_result_without_sources_gives_nothing(artifact):
    message = ToolMessage("текст", tool_call_id="1", name="search_docs")
    message.artifact = artifact
    assert found_sources([message]) == {}


def test_ignores_other_tools():
    assert found_sources([search_result(name="web_search")]) == {}
