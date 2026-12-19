import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langchain_mcp_adapters.tools import MCPToolArtifact

from app.search.citations import UNSUPPORTED, CitedAnswer, cite
from app.search.docs_tool import SEARCH_TOOL, FoundSource, structured_content
from app.search.sources import Source

PR_NK = Source(document="ПР НК В.1", page=18, page_end=20)
CV = Source(document="ЦВ-944", page=5, page_end=5)
FOUND = {"aaaaaa": PR_NK, "bbbbbb": CV, "cccccc": CV}


def search_result(found=FOUND):
    sources = [FoundSource(id=i, **source.model_dump()) for i, source in found.items()]
    return ToolMessage(
        "текст фрагментов",
        tool_call_id="1",
        name=SEARCH_TOOL,
        artifact=MCPToolArtifact(structured_content=structured_content(sources)),
    )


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
    assert cited.sources == (CV, PR_NK)


def test_counts_each_distinct_citation_once():
    found = [search_result({"bbbbbb": CV})]
    cited = cite(found, "[bbbbbb], [BBBBBB], [ffffff] и [ffffff]")
    assert (cited.citations, cited.unsupported) == (("bbbbbb", "ffffff"), ("ffffff",))


def test_written_citation_is_unsupported_even_if_search_found_it():
    cited = cite([search_result({"bbbbbb": CV})], "Норма [ЦВ-944,  стр. 5].")
    assert (cited.sources, cited.unsupported) == ((), ("[ЦВ-944, стр. 5]",))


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
    assert cited.unsupported == (" ".join(written.split()),)


def test_written_citation_of_document_never_found_without_page_word_is_missed():
    answer = "Норма [ГОСТ 1234, 5]."
    cited = cite([search_result()], answer)
    assert (cited.text, cited.unsupported) == (answer, ())


def test_citation_without_any_search_is_unsupported():
    cited = cite([AIMessage("ответ")], "Норма [bbbbbb].")
    assert (cited.sources, cited.unsupported) == ((), ("bbbbbb",))


def test_answer_without_citations_is_left_as_is():
    answer = "Не нашёл в документации."
    cited = cite([search_result({"bbbbbb": CV})], answer)
    assert cited == CitedAnswer(text=answer, citations=(), sources=(), unsupported=())


@pytest.mark.parametrize("document", ["", "   "])
def test_source_without_document_name_marks_no_brackets(document):
    nameless = Source(document=document, page=1, page_end=1)
    answer = "Норма [примечание]."
    cited = cite([search_result({"bbbbbb": nameless})], answer)
    assert (cited.text, cited.unsupported) == (answer, ())
