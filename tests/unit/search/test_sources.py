import pytest
from langchain_core.messages import AIMessage, ToolMessage

from app.search.sources import Source, cited_sources

PR_NK = Source(document="ПР НК В.1", page=18, page_end=20)
CV = Source(document="ЦВ-944", page=5, page_end=5)
PR_NK_7 = Source(document="ПР НК В.1", page=7, page_end=7)


def search_result(*sources, name="search_docs"):
    return ToolMessage(
        "текст фрагментов",
        tool_call_id="1",
        name=name,
        artifact={"structured_content": {"sources": [s.model_dump() for s in sources]}},
    )


def test_keeps_only_cited_sources():
    turn = [search_result(PR_NK, CV, PR_NK_7)]
    assert cited_sources(turn, "Норма [ЦВ-944, стр. 5].") == [CV]


def test_drops_citation_that_search_did_not_find():
    turn = [search_result(CV)]
    assert cited_sources(turn, "[ПР НК В.1, стр. 99] и [ЦВ-944, стр. 5]") == [CV]


def test_follows_order_of_answer():
    turn = [search_result(PR_NK, CV)]
    answer = "[ЦВ-944, стр. 5], потом [ПР НК В.1, стр. 18–20]"
    assert cited_sources(turn, answer) == [CV, PR_NK]


def test_source_cited_twice_or_found_twice_is_listed_once():
    turn = [search_result(CV), search_result(CV)]
    assert cited_sources(turn, "[ЦВ-944, стр. 5] и снова [ЦВ-944, стр. 5]") == [CV]


@pytest.mark.parametrize(
    "citation",
    [
        "[ПР НК В.1, стр. 18–20]",
        "[ПР НК В.1, стр. 18-20]",
        "[ПР НК В.1, стр. 18]",
        "[ПР НК В.1, стр. 20]",
        "[ПР НК В.1, стр. 19–25]",
        "[пр нк  в.1,стр.18]",
    ],
)
def test_citation_with_overlapping_pages_counts(citation):
    turn = [search_result(PR_NK)]
    assert cited_sources(turn, f"Норма {citation}.") == [PR_NK]


@pytest.mark.parametrize(
    "citation",
    ["[ПР НК В.1, стр. 17]", "[ПР НК В.1, стр. 21–22]", "[ПР НК, стр. 18]"],
)
def test_citation_of_other_pages_or_document_does_not_count(citation):
    turn = [search_result(PR_NK)]
    assert cited_sources(turn, f"Норма {citation}.") == []


def test_one_citation_can_match_several_found_sources():
    first = Source(document="ПР НК В.1", page=17, page_end=18)
    turn = [search_result(PR_NK, first)]
    assert cited_sources(turn, "[ПР НК В.1, стр. 18]") == [PR_NK, first]


def test_ignores_other_tools_and_results_without_artifact():
    turn = [
        search_result(CV, name="web_search"),
        ToolMessage("Ошибка поиска", tool_call_id="2", name="search_docs"),
        AIMessage("[ЦВ-944, стр. 5]"),
    ]
    assert cited_sources(turn, "[ЦВ-944, стр. 5]") == []
