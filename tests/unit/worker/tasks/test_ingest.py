import pytest
from celery.exceptions import SoftTimeLimitExceeded
from ollama import ResponseError

from app.db.index_store import IngestRunningError
from app.ingest import source as ingest_source_module
from app.worker.tasks import ingest as ingest_task
from app.worker.tasks.retry import RETRY_ON, TemporaryModelError


def test_ingests_the_given_source(monkeypatch):
    ingested = []
    monkeypatch.setattr(ingest_source_module, "ingest_source", ingested.append)

    ingest_task.ingest_document.run("ЦВ-944")

    assert ingested == ["ЦВ-944"]


def test_busy_lock_queues_the_task_again_without_spending_a_retry(monkeypatch):
    def busy(source):
        raise IngestRunningError

    queued = []
    monkeypatch.setattr(ingest_source_module, "ingest_source", busy)
    monkeypatch.setattr(
        ingest_task.ingest_document,
        "apply_async",
        lambda args, kwargs, **options: queued.append((args, options)),
    )

    result = ingest_task.ingest_document.apply(
        args=["ЦВ-944"], retries=ingest_task.ingest_document.max_retries
    )

    assert result.successful()
    [(args, options)] = queued
    assert list(args) == ["ЦВ-944"]
    assert options["countdown"] == ingest_task.LOCK_WAIT
    assert options["retries"] == ingest_task.ingest_document.max_retries


def test_overloaded_model_is_retried(monkeypatch):
    def overloaded(source):
        raise ResponseError("model is loading", 503)

    monkeypatch.setattr(ingest_source_module, "ingest_source", overloaded)
    with pytest.raises(TemporaryModelError, match="model is loading"):
        ingest_task.ingest_document.__wrapped__("ЦВ-944")


def test_retries_connection_errors():
    assert ingest_task.ingest_document.autoretry_for == RETRY_ON


@pytest.mark.parametrize("error", [ValueError, SoftTimeLimitExceeded])
def test_does_not_retry_errors_that_would_repeat(error):
    assert not issubclass(error, ingest_task.ingest_document.autoretry_for)


def test_time_limits_end_before_redis_delivers_the_task_again():
    redis_visibility_timeout = 3600
    assert (
        ingest_task.ingest_document.soft_time_limit
        < ingest_task.ingest_document.time_limit
        < redis_visibility_timeout
    )
