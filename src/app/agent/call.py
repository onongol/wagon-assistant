import time
from collections.abc import Sequence
from dataclasses import dataclass

from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.runnables.config import merge_configs
from langgraph.graph.state import CompiledStateGraph

from app.agent.errors import AgentError, agent_errors
from app.agent.model_calls import ModelCall, ModelCallRecorder
from app.search.citations import CitedAnswer, cite


@dataclass(frozen=True)
class AgentResult:
    messages: Sequence[BaseMessage]
    cited: CitedAnswer
    seconds: float
    model_calls: Sequence[ModelCall] = ()


def current_turn(messages: Sequence[BaseMessage]) -> Sequence[BaseMessage]:
    start = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
    return messages[start + 1 :]


async def _saved_turn(
    agent: CompiledStateGraph, config: RunnableConfig
) -> Sequence[BaseMessage]:
    state = await agent.aget_state(config)
    messages = state.values.get("messages", [])
    return current_turn(messages) if messages else []


async def ask(
    agent: CompiledStateGraph,
    question: str,
    config: RunnableConfig,
    *,
    time_limit: float,
) -> AgentResult:
    """Ask the agent one question in the thread from `config`.

    `messages` are the messages of this turn, after the question. The answer is
    the last of them, cited against the whole thread.
    Raises `AgentTimeout` after `time_limit` seconds, `ModelUnavailable` when the
    model cannot be reached and `StepLimitExceeded` on the step limit.
    The error carries the messages, model calls and seconds of the unfinished turn.
    """
    recorder = ModelCallRecorder()
    recorded = merge_configs(config, {"callbacks": [recorder]})
    started = time.perf_counter()
    try:
        async with agent_errors(time_limit):
            result = await agent.ainvoke({"messages": [("user", question)]}, recorded)
    except AgentError as error:
        error.seconds = time.perf_counter() - started
        error.model_calls = recorder.calls()
        error.messages = await _saved_turn(agent, config)
        raise
    seconds = time.perf_counter() - started
    thread = result["messages"]
    turn = current_turn(thread)
    return AgentResult(turn, cite(thread, turn[-1].text), seconds, recorder.calls())
