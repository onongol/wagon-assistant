import asyncio
import logging

from langchain_core.runnables import Runnable, RunnableConfig

from app.db.config import DatabaseSettings
from app.monitoring.db.save import Answer, save_relevance
from app.monitoring.judge import Evaluation, evaluate_answer

logger = logging.getLogger(__name__)


async def judge_answer(
    judge: Runnable[str, Evaluation],
    db_settings: DatabaseSettings,
    answer: Answer,
    config: RunnableConfig | None = None,
) -> None:
    try:
        evaluation = await evaluate_answer(
            judge, answer.question, answer.answer, config
        )
        await asyncio.to_thread(
            save_relevance,
            db_settings,
            answer.id,
            evaluation.relevance,
            evaluation.explanation,
        )
    except Exception:
        logger.exception("Judge failed for answer %s", answer.id)
