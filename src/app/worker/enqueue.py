from uuid import UUID

from app.worker.celery_app import celery_app
from app.worker.task_names import JUDGE_TASK


def enqueue_judge(answer_id: UUID) -> None:
    celery_app.send_task(JUDGE_TASK, args=[str(answer_id)])
