import uuid

from app.worker import enqueue, tasks
from app.worker.celery_app import celery_app


def test_enqueue_sends_the_id_as_text_to_the_judge_task(monkeypatch):
    sent = []
    monkeypatch.setattr(
        enqueue.celery_app, "send_task", lambda name, args: sent.append((name, args))
    )
    answer_id = uuid.uuid4()
    enqueue.enqueue_judge(answer_id)
    assert sent == [(tasks.judge_answer.name, [str(answer_id)])]


def test_enqueue_sends_the_source_to_the_ingest_task(monkeypatch):
    sent = []
    monkeypatch.setattr(
        enqueue.celery_app, "send_task", lambda name, args: sent.append((name, args))
    )
    enqueue.enqueue_ingest("ЦВ-944")
    assert sent == [(tasks.ingest_document.name, ["ЦВ-944"])]


def test_only_ingest_leaves_the_queue_of_the_docker_worker():
    def queue(task):
        return celery_app.amqp.router.route({}, task.name)["queue"].name

    assert queue(tasks.ingest_document) == "ingest"
    assert queue(tasks.judge_answer) == "celery"
