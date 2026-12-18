import asyncio
import uuid
from dataclasses import dataclass

from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph

from app.agent import ask
from app.db.config import DatabaseSettings
from app.monitoring.record import record_answer
from app.monitoring.to_answer import to_answer
from app.search.citations import CitedAnswer
from app.tracing.client import Tracing


@dataclass(frozen=True)
class Reply:
    answer_id: uuid.UUID
    cited: CitedAnswer


@dataclass(frozen=True)
class ChatService:
    agent: CompiledStateGraph
    db_settings: DatabaseSettings
    model_name: str
    agent_timeout: float
    tracing: Tracing

    async def answer(self, question: str, thread_id: str) -> Reply:
        """Ask the agent in `thread_id`, record the answer and queue it for the judge.

        Raises the `AgentError` subclasses that `ask` raises; nothing is recorded then.
        """
        config: RunnableConfig = {
            "configurable": {"thread_id": thread_id},
            "callbacks": self.tracing.callbacks,
            "metadata": {"langfuse_session_id": thread_id},
        }

        result = await ask(self.agent, question, config, time_limit=self.agent_timeout)

        answer = to_answer(
            result,
            thread_id=thread_id,
            question=question,
            model=self.model_name,
            trace_id=self.tracing.trace_id,
        )
        await asyncio.to_thread(record_answer, self.db_settings, answer)
        return Reply(answer.id, result.cited)
