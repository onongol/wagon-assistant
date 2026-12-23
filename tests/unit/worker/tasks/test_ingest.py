import pytest
from celery.exceptions import SoftTimeLimitExceeded

from app.db.index_store import IngestRunningError
from app.ingest import source as ingest_source_module
from app.worker.tasks import ingest_document
from app.worker.tasks.retry import RETRY_ON


def test_ingests_the_given_source(monkeypatch):
    ingested = []
    monkeypatch.setattr(ingest_source_module, "ingest_source", ingested.append)

    ingest_document.run("ЦВ-944")

    assert ingested == ["ЦВ-944"]


def test_retries_a_busy_lock_and_connection_errors_only():
    assert set(ingest_document.autoretry_for) == {*RETRY_ON, IngestRunningError}


@pytest.mark.parametrize("error", [ValueError, SoftTimeLimitExceeded])
def test_does_not_retry_errors_that_would_repeat(error):
    assert not issubclass(error, ingest_document.autoretry_for)


def test_time_limits_end_before_redis_delivers_the_task_again():
    redis_visibility_timeout = 3600
    assert (
        ingest_document.soft_time_limit
        < ingest_document.time_limit
        < redis_visibility_timeout
    )
