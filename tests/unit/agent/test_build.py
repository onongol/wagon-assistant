import asyncio

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from pydantic import Field

from app.agent.build import open_agent
from app.agent.prompt import SYSTEM_PROMPT


class FakeModel(GenericFakeChatModel):
    tools: list[str] = Field(default_factory=list)
    prompts: list = Field(default_factory=list)

    def bind_tools(self, tools, **kwargs):
        self.tools = [tool.name for tool in tools]
        return self

    def _generate(self, messages, *args, **kwargs):
        self.prompts.append(messages)
        return super()._generate(messages, *args, **kwargs)


def run_turns(model, *turns):
    async def run():
        async with open_agent(model) as agent:
            for thread_id, text in turns:
                await agent.ainvoke(
                    {"messages": [("user", text)]},
                    {"configurable": {"thread_id": thread_id}},
                )

    asyncio.run(run())


def texts(messages):
    return [message.text for message in messages]


def test_model_gets_search_tool_and_system_prompt():
    model = FakeModel(messages=iter([AIMessage("ответ")]))
    run_turns(model, ("1", "вопрос"))
    assert model.tools == ["search_docs"]
    [prompt] = model.prompts
    assert texts(prompt) == [SYSTEM_PROMPT, "вопрос"]


def test_search_error_is_returned_to_the_model():
    # The server rejects an empty query before it needs the model or database.
    call = {"name": "search_docs", "args": {"query": ""}, "id": "call-1"}
    model = FakeModel(
        messages=iter([AIMessage("", tool_calls=[call]), AIMessage("ответ")])
    )
    run_turns(model, ("1", "вопрос"))
    result = model.prompts[1][-1]
    assert result.tool_call_id == "call-1"
    assert result.status == "error"
    assert "search_docs" in result.text


def test_history_is_kept_separately_for_each_thread():
    model = FakeModel(messages=iter([AIMessage(f"ответ {n}") for n in (1, 2, 3)]))
    run_turns(model, ("1", "первый"), ("2", "чужой"), ("1", "второй"))
    assert texts(model.prompts[1][1:]) == ["чужой"]
    assert texts(model.prompts[2][1:]) == ["первый", "ответ 1", "второй"]
