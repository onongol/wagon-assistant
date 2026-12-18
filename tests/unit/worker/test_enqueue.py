import uuid

from app.worker import enqueue, tasks


def test_enqueue_sends_the_id_as_text_to_the_judge_task(monkeypatch):
    sent = []
    monkeypatch.setattr(
        enqueue.celery_app, "send_task", lambda name, args: sent.append((name, args))
    )
    answer_id = uuid.uuid4()
    enqueue.enqueue_judge(answer_id)
    assert sent == [(tasks.judge_answer.name, [str(answer_id)])]
