from app.db.index_store import IngestRunningError
from app.worker.celery_app import celery_app
from app.worker.task_names import INGEST_TASK
from app.worker.tasks.retry import BACKOFF, RETRY_ON


@celery_app.task(
    name=INGEST_TASK,
    autoretry_for=(*RETRY_ON, IngestRunningError),
    **BACKOFF,
    soft_time_limit=1800,
    time_limit=1860,
)
def ingest_document(source: str) -> None:
    from app.ingest.source import ingest_source

    ingest_source(source)
