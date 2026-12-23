from pathlib import Path

import pytest

from app.ingest.document import MANIFEST, ListedDocument
from app.worker import enqueue, ingest_all
from app.worker.task_names import INGEST_TASK


@pytest.fixture
def queued(monkeypatch):
    sent = []
    monkeypatch.setattr(
        enqueue.celery_app, "send_task", lambda name, args: sent.append((name, args))
    )
    return sent


def list_sources(monkeypatch, *sources):
    manifests = []

    def load_documents(manifest):
        manifests.append(manifest)
        return [ListedDocument(file=Path("a.pdf"), source=source) for source in sources]

    monkeypatch.setattr(ingest_all, "load_documents", load_documents)
    return manifests


def test_queues_one_task_per_document(monkeypatch, queued):
    manifests = list_sources(monkeypatch, "ПР НК В.1", "ЦВ-944")

    ingest_all.main()

    assert manifests == [MANIFEST]
    assert queued == [(INGEST_TASK, ["ПР НК В.1"]), (INGEST_TASK, ["ЦВ-944"])]


@pytest.mark.parametrize(
    ("sources", "message"), [([], "No sources"), (["ЦВ-944", "ЦВ-944"], "Repeated")]
)
def test_bad_manifest_queues_nothing(monkeypatch, queued, sources, message):
    list_sources(monkeypatch, *sources)

    with pytest.raises(ValueError, match=message):
        ingest_all.main()

    assert queued == []
