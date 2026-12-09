import asyncio
import signal

from langchain_core.messages import AIMessage
from langgraph.graph.state import CompiledStateGraph

from app.agent import open_agent
from app.config import get_settings
from app.llm import get_chat_model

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
    async for message, _ in agent.astream(
        {"messages": [("user", question)]}, THREAD, stream_mode="messages"
    ):
        if isinstance(message, AIMessage):
            print(message.text, end="", flush=True)
    print()


async def run_chat() -> None:
    async with open_agent(get_chat_model(get_settings())) as agent:
        while (question := read_question()) not in ("", "exit"):
            await print_answer(agent, question)


def main() -> None:
    try:
        asyncio.run(run_chat())
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()
