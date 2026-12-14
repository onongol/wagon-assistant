import asyncio
import signal

from langgraph.graph.state import CompiledStateGraph

from app.agent import answer_of, open_agent
from app.config import get_settings
from app.llm import get_chat_model
from app.search.sources import cite

THREAD = {"configurable": {"thread_id": "terminal"}}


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
    result = await agent.ainvoke({"messages": [("user", question)]}, THREAD)
    answer, _ = answer_of(result)
    print(cite(result["messages"], answer.answer).text)


async def run_chat() -> None:
    settings = get_settings()
    async with open_agent(
        get_chat_model(settings), settings.structured_output
    ) as agent:
        while (question := read_question()) not in ("", "exit"):
            await print_answer(agent, question)


def main() -> None:
    try:
        asyncio.run(run_chat())
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()
