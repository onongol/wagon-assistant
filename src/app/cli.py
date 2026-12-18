import asyncio
import signal

from langgraph.errors import GraphRecursionError
from langgraph.graph.state import CompiledStateGraph

from app.agent import open_agent
from app.config import get_settings
from app.llm import get_chat_model
from app.search.citations import cite

THREAD = {"configurable": {"thread_id": "terminal"}}
STEP_LIMIT_EXCEEDED = "агент превысил лимит шагов и не дал ответа."


def read_question() -> str:
    # asyncio's own handler would ignore the first Ctrl+C while input() waits.
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        return input("\nВы: ").strip()
    except EOFError, KeyboardInterrupt:
        print()
        return ""
    finally:
        signal.signal(signal.SIGINT, previous)


async def print_answer(agent: CompiledStateGraph, question: str) -> None:
    print("Модель: ", end="", flush=True)
    try:
        result = await agent.ainvoke({"messages": [("user", question)]}, THREAD)
    except GraphRecursionError:
        print(STEP_LIMIT_EXCEEDED)
        return
    messages = result["messages"]
    print(cite(messages, messages[-1].text).text)


async def run_chat() -> None:
    settings = get_settings()
    model = get_chat_model(settings, settings.llm_provider, settings.llm_model)
    async with open_agent(model) as agent:
        while (question := read_question()) not in ("", "exit"):
            await print_answer(agent, question)


def main() -> None:
    try:
        asyncio.run(run_chat())
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()
