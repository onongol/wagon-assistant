from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.monitoring.current_turn import current_turn


def turn(question, answer, call_id):
    return [
        HumanMessage(question),
        AIMessage(
            "",
            tool_calls=[{"name": "search_docs", "args": {"query": "q"}, "id": call_id}],
        ),
        ToolMessage("текст", tool_call_id=call_id, name="search_docs"),
        AIMessage(answer),
    ]


def test_first_turn_is_everything_after_question():
    messages = turn("Какая толщина гребня?", "Не менее 24 мм", "1")
    assert current_turn(messages) == messages[1:]


def test_earlier_turns_are_skipped():
    first = turn("Какая толщина гребня?", "Не менее 24 мм", "1")
    second = turn("А под погрузку?", "Не менее 25 мм", "2")
    assert current_turn(first + second) == second[1:]
