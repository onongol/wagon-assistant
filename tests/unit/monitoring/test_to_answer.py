from langchain_core.messages import AIMessage, ToolMessage

from app.monitoring.to_answer import to_answer
from app.search.sources import CitationCheck, Source

CV = Source(document="ЦВ-944", page=5, page_end=5)
FAKE = Source(document="ЦВ-944", page=99, page_end=99)
NO_CITATIONS = CitationCheck(citations=[], sources=[], unsupported=[])


def search_call(call_id):
    return AIMessage(
        "",
        tool_calls=[{"name": "search_docs", "args": {"query": "q"}, "id": call_id}],
        usage_metadata={"input_tokens": 100, "output_tokens": 10, "total_tokens": 110},
    )


def search_result(call_id, name="search_docs"):
    return ToolMessage("[ПР НК В.1, стр. 3]\nтекст", tool_call_id=call_id, name=name)


def final_answer(text="Не менее 25 мм"):
    return AIMessage(
        text,
        usage_metadata={"input_tokens": 300, "output_tokens": 40, "total_tokens": 340},
    )


def two_searches():
    return [
        search_call("1"),
        search_result("1"),
        search_call("2"),
        search_result("2"),
        final_answer(),
    ]


def make_answer(turn, citations=NO_CITATIONS):
    return to_answer("thread-1", "А под погрузку?", turn, "ollama:test", 2.5, citations)


def test_copies_thread_question_model_and_time():
    answer = make_answer(two_searches())
    assert (answer.thread_id, answer.question, answer.model, answer.response_time) == (
        "thread-1",
        "А под погрузку?",
        "ollama:test",
        2.5,
    )


def test_takes_text_of_last_message():
    assert make_answer(two_searches()).answer == "Не менее 25 мм"


def test_sums_tokens_over_every_model_call():
    answer = make_answer(two_searches())
    assert (answer.input_tokens, answer.output_tokens) == (500, 60)


def test_counts_search_calls():
    assert make_answer(two_searches()).search_calls == 2


def test_ignores_other_tools():
    turn = [search_call("1"), search_result("1", name="web_search"), final_answer()]
    assert make_answer(turn).search_calls == 0


def test_without_usage_metadata_counts_zero_tokens():
    answer = make_answer([AIMessage("ответ без поиска")])
    assert (answer.input_tokens, answer.output_tokens, answer.search_calls) == (0, 0, 0)


def test_gives_each_answer_new_id():
    turn = [final_answer()]
    assert make_answer(turn).id != make_answer(turn).id


def test_counts_citations_and_unsupported_ones():
    citations = CitationCheck(citations=[CV, FAKE], sources=[CV], unsupported=[FAKE])
    answer = make_answer([final_answer()], citations)
    assert (answer.citations, answer.unsupported_citations) == (2, 1)
