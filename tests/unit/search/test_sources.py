import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, ToolMessage

from app.ingest.chunk import chunk_key
from app.search.sources import (
    UNSUPPORTED,
    CitedAnswer,
    FoundSource,
    Source,
    chunk_id,
    cite,
    found_source_of,
    found_sources,
)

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


def test_chunk_id_is_the_start_of_the_stored_id():
    first = Document(id=chunk_key("ПР НК В.1", "первый"), page_content="первый")
    second = Document(id=chunk_key("ПР НК В.1", "второй"), page_content="второй")
    assert chunk_id(first) == first.id[:6]
    assert len(chunk_id(first)) == 6
    assert chunk_id(first) != chunk_id(second)


def test_chunk_without_id_has_no_citation_number():
    with pytest.raises(ValueError, match="no id"):
        chunk_id(Document(page_content="текст"))


@pytest.mark.parametrize("stored_id", ["ЦВ-944:7", "3f9a0c", "3F9A0C" + "0" * 26])
def test_chunk_id_rejects_ids_that_are_not_content_hashes(stored_id):
    with pytest.raises(ValueError, match="make ingest"):
        chunk_id(Document(id=stored_id, page_content="текст"))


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


@pytest.mark.parametrize(
    ("answer", "text"),
    [
        ("Норма [aaaaaa].", "Норма [ПР НК В.1, стр. 18–20]."),
        ("Норма [AAAAAA].", "Норма [ПР НК В.1, стр. 18–20]."),
        ("Норма [ bbbbbb ].", "Норма [ЦВ-944, стр. 5]."),
        ("Норма [aaaaaa, bbbbbb].", "Норма [ПР НК В.1, стр. 18–20] [ЦВ-944, стр. 5]."),
        ("Норма [aaaaaa; bbbbbb].", "Норма [ПР НК В.1, стр. 18–20] [ЦВ-944, стр. 5]."),
        ("Норма [bbbbbb, cccccc].", "Норма [ЦВ-944, стр. 5]."),
        ("Норма [ffffff].", f"Норма {UNSUPPORTED}."),
        (
            "Норма [ЦВ-944, стр. 5].",
            f"Норма [ЦВ-944, стр. 5] {UNSUPPORTED}.",
        ),
        (
            "Без ссылок, [примечание], [123] и [рис. 3].",
            "Без ссылок, [примечание], [123] и [рис. 3].",
        ),
    ],
)
def test_renders_citations(answer, text):
    found = [search_result()]
    assert cite(found, answer).text == text


def test_lists_cited_sources_once_in_order_of_answer():
    found = [search_result()]
    cited = cite(found, "[bbbbbb], [aaaaaa], [cccccc] и снова [bbbbbb]")
    assert cited.sources == [CV, PR_NK]


def test_counts_each_distinct_citation_once():
    found = [search_result({"bbbbbb": CV})]
    cited = cite(found, "[bbbbbb], [BBBBBB], [ffffff] и [ffffff]")
    assert (cited.citations, cited.unsupported) == (["bbbbbb", "ffffff"], ["ffffff"])


def test_written_citation_is_unsupported_even_if_search_found_it():
    cited = cite([search_result({"bbbbbb": CV})], "Норма [ЦВ-944,  стр. 5].")
    assert (cited.sources, cited.unsupported) == ([], ["[ЦВ-944, стр. 5]"])


@pytest.mark.parametrize(
    "written",
    [
        "[ЦВ-944, стр 5]",
        "[ЦВ-944, с. 5]",
        "[ПР НК В.1, п. 2.8.3]",
        "[ПР НК В.1, пункт 2.8.3]",
        "[ЦВ-944, 5]",
        "[цв-944]",
        "[ПР  НК В.1, 18]",
        "[ГОСТ 1234, стр. 7]",
        "[ГОСТ 1234, пункт 4]",
    ],
)
def test_written_citation_in_other_form_is_marked_unsupported(written):
    cited = cite([search_result()], f"Норма {written}.")
    assert cited.text == f"Норма {written} {UNSUPPORTED}."
    assert cited.unsupported == [" ".join(written.split())]


def test_written_citation_of_document_never_found_without_page_word_is_missed():
    answer = "Норма [ГОСТ 1234, 5]."
    cited = cite([search_result()], answer)
    assert (cited.text, cited.unsupported) == (answer, [])


def test_citation_without_any_search_is_unsupported():
    cited = cite([AIMessage("ответ")], "Норма [bbbbbb].")
    assert (cited.sources, cited.unsupported) == ([], ["bbbbbb"])


def test_answer_without_citations_is_left_as_is():
    answer = "Не нашёл в документации."
    cited = cite([search_result({"bbbbbb": CV})], answer)
    assert cited == CitedAnswer(text=answer, citations=[], sources=[], unsupported=[])
