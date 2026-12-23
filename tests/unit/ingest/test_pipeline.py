from pathlib import Path

import pytest

from app.db.config import DatabaseSettings
from app.indexing.report import SyncReport
from app.ingest import pipeline
from app.ingest.document import ListedDocument


class FakeWorld:
    def __init__(self):
        self.calls = []
        self.synced = None
        self.embeddings = object()

    def load_documents(self, manifest):
        self.calls.append(("load_documents", manifest))
        return [
            ListedDocument(file=Path("a.pdf"), source="ПР НК В.1"),
            ListedDocument(file=Path("b.pdf"), source="ЦВ-944"),
        ]

    def prepare_database(self, settings):
        self.calls.append(("prepare_database", settings))

    def get_embeddings(self, settings):
        return self.embeddings

    def sync_index(
        self, db_settings, embedding_model, sources, chunk, embeddings, *, full
    ):
        self.calls.append(("sync_index", db_settings))
        self.synced = {
            "embedding_model": embedding_model,
            "sources": sources,
            "chunk": chunk,
            "embeddings": embeddings,
            "full": full,
        }
        return SyncReport(added=2, embedded=3)

    def parse_document(self, file):
        self.calls.append(("parse_document", file))
        return {"file": file.name, "marked": False}

    def mark_page_furniture(self, document):
        document["marked"] = True

    def chunk_document(self, document, source):
        return [(document["file"], document["marked"], source)]


@pytest.fixture
def db_settings():
    return DatabaseSettings(_env_file=None, password="secret")


@pytest.fixture
def world(monkeypatch, make_settings, db_settings):
    world = FakeWorld()
    settings = make_settings()
    monkeypatch.setattr(pipeline, "get_settings", lambda: settings)
    monkeypatch.setattr(pipeline, "get_database_settings", lambda: db_settings)
    for name in (
        "load_documents",
        "prepare_database",
        "get_embeddings",
        "sync_index",
        "parse_document",
        "mark_page_furniture",
        "chunk_document",
    ):
        monkeypatch.setattr(pipeline, name, getattr(world, name))
    return world


def test_syncs_the_manifest_sources_with_the_configured_model(world, db_settings):
    pipeline.main([])

    assert world.calls == [
        ("load_documents", pipeline.MANIFEST),
        ("prepare_database", db_settings),
        ("sync_index", db_settings),
    ]
    assert world.synced["embedding_model"] == "embedding-model"
    assert world.synced["sources"] == ["ПР НК В.1", "ЦВ-944"]
    assert world.synced["embeddings"] is world.embeddings
    assert world.synced["full"] is False


def test_full_flag_reaches_sync(world):
    pipeline.main(["--full"])
    assert world.synced["full"] is True


def test_chunker_parses_the_listed_file_of_the_source(world):
    pipeline.main([])
    world.calls.clear()

    chunks = world.synced["chunk"]("ЦВ-944")

    assert world.calls == [("parse_document", Path("b.pdf"))]
    assert chunks == [("b.pdf", True, "ЦВ-944")]


def test_unknown_argument_stops_before_loading(world):
    with pytest.raises(SystemExit):
        pipeline.main(["--fulll"])
    assert world.calls == []
