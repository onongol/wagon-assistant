import asyncio
import signal

from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph

from app.agent import AgentError, ask, open_agent
from app.llm.config import get_settings
from app.llm.models import get_chat_model

THREAD: RunnableConfig = {"configurable": {"thread_id": "terminal"}}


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


async def print_answer(
    agent: CompiledStateGraph, question: str, time_limit: float
) -> None:
    print("Модель: ", end="", flush=True)
    try:
        result = await ask(agent, question, THREAD, time_limit=time_limit)
    except AgentError as error:
        print(error.message)
        return
    print(result.cited.text)


async def run_chat() -> None:
    settings = get_settings()
    model = get_chat_model(settings, settings.llm_provider, settings.llm_model)
    async with open_agent(model) as agent:
        while (question := read_question()) not in ("", "exit"):
            await print_answer(agent, question, settings.agent_timeout)


def main() -> None:
    try:
        asyncio.run(run_chat())
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()
