import logging

from celery import Task

from app.db.index_store import IngestRunningError
from app.worker.celery_app import celery_app
from app.worker.task_names import INGEST_TASK
from app.worker.tasks.retry import BACKOFF, RETRY_ON, temporary_model_errors

LOCK_WAIT = 60

logger = logging.getLogger(__name__)


@celery_app.task(
    bind=True,
    name=INGEST_TASK,
    autoretry_for=RETRY_ON,
    **BACKOFF,
    soft_time_limit=1800,
    time_limit=1860,
)
def ingest_document(self: Task, source: str) -> None:
    from app.ingest.source import ingest_source

    try:
        with temporary_model_errors():
            ingest_source(source)
    except IngestRunningError:
        logger.info("%s: another ingest is running, wait %d s", source, LOCK_WAIT)
        self.signature_from_request(countdown=LOCK_WAIT).apply_async()
