import asyncio

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, ToolMessage
from pydantic import Field

from app.agent import (
    ANSWER_SENT,
    STRUCTURED_RULE,
    SYSTEM_PROMPT,
    FinalAnswer,
    answer_of,
    open_agent,
)


class FakeModel(GenericFakeChatModel):
    tools: list[str] = Field(default_factory=list)
    prompts: list = Field(default_factory=list)

    def bind_tools(self, tools, **kwargs):
        self.tools = [tool.name for tool in tools]
        return self

    def _generate(self, messages, *args, **kwargs):
        self.prompts.append(messages)
        return super()._generate(messages, *args, **kwargs)


def ask(model, *turns, structured=False):
    async def run():
        async with open_agent(model, structured) as agent:
            return [
                await agent.ainvoke(
                    {"messages": [("user", text)]},
                    {"configurable": {"thread_id": thread_id}},
                )
                for thread_id, text in turns
            ]

    return asyncio.run(run())


def final_answer_call(answer, citations=()):
    args = {"answer": answer, "citations": [dict(c) for c in citations]}
    return AIMessage(
        "", tool_calls=[{"name": "FinalAnswer", "args": args, "id": "final-1"}]
    )


def texts(messages):
    return [message.text for message in messages]


def test_model_gets_search_tool_and_system_prompt():
    model = FakeModel(messages=iter([AIMessage("ответ")]))
    ask(model, ("1", "вопрос"))
    assert model.tools == ["search_docs"]
    [prompt] = model.prompts
    assert texts(prompt) == [SYSTEM_PROMPT, "вопрос"]


def test_search_error_is_returned_to_the_model():
    # The server rejects an empty query before it needs the model or database.
    call = {"name": "search_docs", "args": {"query": ""}, "id": "call-1"}
    model = FakeModel(
        messages=iter([AIMessage("", tool_calls=[call]), AIMessage("ответ")])
    )
    ask(model, ("1", "вопрос"))
    result = model.prompts[1][-1]
    assert result.tool_call_id == "call-1"
    assert result.status == "error"
    assert "search_docs" in result.text


def test_history_is_kept_separately_for_each_thread():
    model = FakeModel(messages=iter([AIMessage(f"ответ {n}") for n in (1, 2, 3)]))
    ask(model, ("1", "первый"), ("2", "чужой"), ("1", "второй"))
    assert texts(model.prompts[1][1:]) == ["чужой"]
    assert texts(model.prompts[2][1:]) == ["первый", "ответ 1", "второй"]


def test_plain_mode_answers_with_text_of_last_message():
    model = FakeModel(messages=iter([AIMessage("ответ [bbbbbb]")]))
    [result] = ask(model, ("1", "вопрос"))
    assert answer_of(result) == (FinalAnswer(answer="ответ [bbbbbb]"), False)


def test_structured_mode_adds_final_answer_tool_and_rule():
    model = FakeModel(messages=iter([final_answer_call("ответ")]))
    ask(model, ("1", "вопрос"), structured=True)
    assert model.tools == ["search_docs", "FinalAnswer"]
    assert texts(model.prompts[0])[0] == SYSTEM_PROMPT + STRUCTURED_RULE


def test_structured_answer_is_read_with_its_quotes():
    citations = [
        {"id": "[BBBBBB]", "quote": "не менее 25 мм"},
        {"id": "bbbbbb", "quote": "бракуется"},
    ]
    model = FakeModel(messages=iter([final_answer_call("ответ [bbbbbb]", citations)]))
    [result] = ask(model, ("1", "вопрос"), structured=True)
    answer, structured = answer_of(result)
    assert (answer.answer, structured) == ("ответ [bbbbbb]", True)
    assert answer.quotes == {"bbbbbb": ["не менее 25 мм", "бракуется"]}
    last = result["messages"][-1]
    assert isinstance(last, ToolMessage)
    assert last.text == ANSWER_SENT


def test_plain_text_in_structured_mode_falls_back_to_text_without_quotes():
    model = FakeModel(messages=iter([AIMessage("ответ")]))
    [result] = ask(model, ("1", "вопрос"), structured=True)
    assert answer_of(result) == (FinalAnswer(answer="ответ"), False)


def test_structured_answer_of_earlier_turn_is_not_reused():
    model = FakeModel(
        messages=iter([final_answer_call("первый ответ"), AIMessage("второй ответ")])
    )
    _, second = ask(model, ("1", "первый"), ("1", "второй"), structured=True)
    assert answer_of(second) == (FinalAnswer(answer="второй ответ"), False)
