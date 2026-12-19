from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager

from langchain.agents import create_agent
from langchain.agents.middleware import ToolCallLimitMiddleware
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import CompiledStateGraph

from app.agent.prompt import SYSTEM_PROMPT
from app.agent.tools import open_docs_tools
from app.search.docs_tool import SEARCH_TOOL

MAX_SEARCHES = 3
RETRIES_AFTER_LIMIT = 4
SEARCH_ROUND_STEPS = 3
MODEL_ROUND_STEPS = 2
# A search is model -> limit check -> tools; a search refused after the limit and
# the final answer are model -> limit check. LangGraph counts one more step for
# the input, so this lets through exactly the searches, the retries and the answer.
MAX_STEPS = (
    SEARCH_ROUND_STEPS * MAX_SEARCHES
    + MODEL_ROUND_STEPS * (RETRIES_AFTER_LIMIT + 1)
    + 1
)


def build_agent(model: BaseChatModel, tools: Sequence[BaseTool]) -> CompiledStateGraph:
    """Build the agent over `tools`; chat history is kept in memory per `thread_id`."""
    return create_agent(
        model,
        tools,
        system_prompt=SYSTEM_PROMPT,
        checkpointer=InMemorySaver(),
        middleware=[
            ToolCallLimitMiddleware(tool_name=SEARCH_TOOL, run_limit=MAX_SEARCHES)
        ],
    ).with_config(recursion_limit=MAX_STEPS)


@asynccontextmanager
async def open_agent(model: BaseChatModel) -> AsyncIterator[CompiledStateGraph]:
    """Start the document search server and yield an agent over its tools."""
    async with open_docs_tools() as tools:
        yield build_agent(model, tools)
