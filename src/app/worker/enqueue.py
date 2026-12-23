from uuid import UUID

from app.worker.celery_app import celery_app
from app.worker.task_names import INGEST_TASK, JUDGE_TASK


def enqueue_judge(answer_id: UUID) -> None:
    celery_app.send_task(JUDGE_TASK, args=[str(answer_id)])


def enqueue_ingest(source: str) -> None:
    celery_app.send_task(INGEST_TASK, args=[source])
