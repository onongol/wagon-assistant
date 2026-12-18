from uuid import UUID

from app.worker.celery_app import celery_app

JUDGE_TASK = "app.worker.tasks.judge_answer"


def enqueue_judge(answer_id: UUID) -> None:
    celery_app.send_task(JUDGE_TASK, args=[str(answer_id)])
