from celery import Celery

from app.worker.config import get_redis_settings
from app.worker.task_names import INGEST_TASK

INGEST_QUEUE = "ingest"


class WorkerCelery(Celery):
    def on_configure(self) -> None:
        self.conf.broker_url = get_redis_settings().url


celery_app = WorkerCelery("wagon_assistant", include=["app.worker.tasks"])
celery_app.conf.update(
    task_routes={INGEST_TASK: {"queue": INGEST_QUEUE}},
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    task_retry_on_worker_lost=True,
    worker_prefetch_multiplier=1,
    task_ignore_result=True,
    broker_connection_retry_on_startup=True,
    broker_transport_options={"socket_connect_timeout": 2, "socket_timeout": 5},
    task_publish_retry_policy={
        "max_retries": 1,
        "interval_start": 0,
        "interval_step": 0.5,
        "interval_max": 0.5,
    },
)
