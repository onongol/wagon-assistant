import pytest
from langchain_core.messages import AIMessage, ToolMessage

from app.agent import AgentResult, AgentTimeout, ModelCall
from app.monitoring.db.save import LlmCall
from app.monitoring.to_answer import to_answer
from app.search.citations import CitedAnswer
from app.search.sources import Source

CV = Source(document="ЦВ-944", page=5, page_end=5)
NO_CITATIONS = CitedAnswer(
    text="Не менее 25 мм", citations=[], sources=[], unsupported=[]
)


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


def make_answer(messages, cited=NO_CITATIONS, model_calls=()):
    return answer_of(
        AgentResult(
            messages=messages, cited=cited, seconds=2.5, model_calls=model_calls
        )
    )


def answer_of(outcome):
    return to_answer(
        outcome,
        thread_id="thread-1",
        question="А под погрузку?",
        model="ollama:test",
        trace_id="trace-1",
    )


def test_copies_thread_question_model_time_and_trace():
    answer = make_answer(two_searches())
    assert (
        answer.thread_id,
        answer.question,
        answer.model,
        answer.response_time,
        answer.trace_id,
    ) == ("thread-1", "А под погрузку?", "ollama:test", 2.5, "trace-1")


def test_takes_text_with_citations_as_the_user_sees_it():
    cited = CitedAnswer(
        text="Не менее 25 мм [ЦВ-944, стр. 5]",
        citations=["bbbbbb"],
        sources=[CV],
        unsupported=[],
    )
    turn = [final_answer("Не менее 25 мм [bbbbbb]")]
    assert make_answer(turn, cited).answer == "Не менее 25 мм [ЦВ-944, стр. 5]"


def test_sums_tokens_over_every_model_call():
    answer = make_answer(two_searches())
    assert (answer.input_tokens, answer.output_tokens) == (500, 60)


def test_counts_search_calls():
    assert make_answer(two_searches()).search_calls == 2


def test_counts_model_calls():
    assert make_answer(two_searches()).model_calls == 3


@pytest.mark.parametrize(
    ("metadata", "stop_reason"),
    [
        ({"done_reason": "length"}, "length"),
        (
            {"finish_reason": "MAX_TOKENS", "normalized_finish_reason": "length"},
            "length",
        ),
        ({}, None),
    ],
)
def test_takes_stop_reason_from_the_last_message(metadata, stop_reason):
    turn = [AIMessage("ответ", response_metadata=metadata)]
    assert make_answer(turn).stop_reason == stop_reason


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
    cited = CitedAnswer(
        text="", citations=["bbbbbb", "ffffff"], sources=[CV], unsupported=["ffffff"]
    )
    answer = make_answer([final_answer()], cited)
    assert (answer.citations, answer.unsupported_citations) == (2, 1)


def test_numbers_model_calls_from_one():
    calls = [
        ModelCall(seconds=1.5, input_tokens=100, output_tokens=10, has_tool_calls=True),
        ModelCall(
            seconds=2.5, input_tokens=300, output_tokens=40, has_tool_calls=False
        ),
    ]
    assert make_answer([final_answer()], model_calls=calls).llm_calls == (
        LlmCall(
            step=1,
            input_tokens=100,
            output_tokens=10,
            seconds=1.5,
            has_tool_calls=True,
        ),
        LlmCall(
            step=2,
            input_tokens=300,
            output_tokens=40,
            seconds=2.5,
            has_tool_calls=False,
        ),
    )


def test_failed_turn_keeps_its_interrupted_call():
    error = AgentTimeout()
    error.model_calls = [ModelCall(seconds=60.0)]
    assert answer_of(error).llm_calls == (
        LlmCall(
            step=1,
            input_tokens=None,
            output_tokens=None,
            seconds=60.0,
            has_tool_calls=None,
        ),
    )
