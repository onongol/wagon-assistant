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

    The result has the messages of this turn, without the question, and its last
    message as the answer, cited against the whole thread.

    Raises an `AgentError` with the messages, model calls and seconds of the
    unfinished turn:
    - `AgentTimeout`: the turn took longer than `time_limit` seconds;
    - `ModelUnavailable`: the model cannot be reached or is overloaded;
    - `StepLimitExceeded`: the agent reached its step limit;
    - `AgentFailed`: the agent failed for any other reason.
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
