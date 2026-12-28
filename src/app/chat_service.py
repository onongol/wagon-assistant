import asyncio
import logging
import uuid
from dataclasses import dataclass

from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph

from app.agent import AgentError, AgentResult, ask
from app.db.config import DatabaseSettings
from app.monitoring.db.save import Answer
from app.monitoring.record import record_answer
from app.monitoring.to_answer import to_answer
from app.search.citations import CitedAnswer
from app.tracing.client import Tracing

logger = logging.getLogger(__name__)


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

        Raises the `AgentError` subclasses that `ask` raises; the turn is recorded
        without an answer then, and the judge skips it.
        """
        config: RunnableConfig = {
            "configurable": {"thread_id": thread_id},
            "callbacks": self.tracing.callbacks,
            "metadata": {"langfuse_session_id": thread_id},
        }

        try:
            result = await ask(
                self.agent, question, config, time_limit=self.agent_timeout
            )
        except AgentError as error:
            try:
                await self._record(error, question, thread_id)
            except Exception:
                logger.exception("Could not record the failed turn")
            raise

        answer = await self._record(result, question, thread_id)
        return Reply(answer.id, result.cited)

    async def _record(
        self, outcome: AgentResult | AgentError, question: str, thread_id: str
    ) -> Answer:
        answer = to_answer(
            outcome,
            thread_id=thread_id,
            question=question,
            model=self.model_name,
            trace_id=self.tracing.trace_id,
        )
        await asyncio.to_thread(record_answer, self.db_settings, answer)
        return answer
