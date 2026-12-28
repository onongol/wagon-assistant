import logging

from app.db.config import DatabaseSettings
from app.monitoring.db.save import Answer, save_answer
from app.worker.enqueue import enqueue_judge

logger = logging.getLogger(__name__)


def record_answer(settings: DatabaseSettings, answer: Answer) -> None:
    save_answer(settings, answer)
    if answer.answer is None:
        return
    try:
        enqueue_judge(answer.id)
    except Exception:
        logger.exception("Could not queue the judge for answer %s", answer.id)
