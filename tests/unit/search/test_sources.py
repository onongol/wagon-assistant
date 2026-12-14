import pytest
from langchain_core.messages import AIMessage, ToolMessage

from app.search.sources import UNSUPPORTED, Source, check_citations, mark_unsupported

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


def cited_sources(messages, answer):
    return check_citations(messages, answer).sources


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


def test_citation_that_search_did_not_find_is_unsupported():
    turn = [search_result(CV)]
    check = check_citations(turn, "[ПР НК В.1, стр. 99] и [ЦВ-944, стр. 5]")
    assert check.unsupported == [Source(document="ПР НК В.1", page=99, page_end=99)]


def test_citation_without_any_search_is_unsupported():
    check = check_citations([AIMessage("ответ")], "Норма [ЦВ-944, стр. 5].")
    assert check.unsupported == [CV]


def test_counts_each_distinct_citation_once():
    turn = [search_result(CV)]
    answer = "[ЦВ-944, стр. 5], [ЦВ-944, стр. 5] и [ЦВ-944, стр. 6]"
    check = check_citations(turn, answer)
    assert (len(check.citations), len(check.unsupported)) == (2, 1)


def test_answer_without_citations_has_nothing_to_check():
    check = check_citations([search_result(CV)], "Не нашёл в документации.")
    assert (check.citations, check.sources, check.unsupported) == ([], [], [])


def test_marks_every_unsupported_citation_and_keeps_the_rest():
    fake = Source(document="ПР НК В.1", page=99, page_end=99)
    answer = "А [ПР НК В.1, стр. 99]. Б [ЦВ-944, стр. 5]. В [ПР НК В.1, стр. 99]."
    assert mark_unsupported(answer, [fake]) == (
        f"А [ПР НК В.1, стр. 99] {UNSUPPORTED}. Б [ЦВ-944, стр. 5]. "
        f"В [ПР НК В.1, стр. 99] {UNSUPPORTED}."
    )


def test_nothing_unsupported_leaves_answer_as_is():
    answer = "Норма [ЦВ-944, стр. 5]."
    assert mark_unsupported(answer, []) == answer
