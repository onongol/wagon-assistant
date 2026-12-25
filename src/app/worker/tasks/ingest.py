import logging

from celery import Task
from celery.signals import worker_init
from celery.worker import WorkController
from pydantic import ValidationError

from app.db.index_store import IngestRunningError
from app.llm.config import get_settings
from app.worker.celery_app import INGEST_QUEUE, celery_app
from app.worker.task_names import INGEST_TASK
from app.worker.tasks.retry import BACKOFF, RETRY_ON, temporary_model_errors

LOCK_WAIT = 60

logger = logging.getLogger(__name__)


@worker_init.connect
def _check_settings(sender: WorkController, **_: object) -> None:
    if INGEST_QUEUE not in sender.app.amqp.queues.consume_from:
        return
    try:
        get_settings()
    except ValidationError as error:
        raise SystemExit(f"Ingest settings are invalid: {error}") from error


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
