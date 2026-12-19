from pathlib import Path

import pytest
from langchain_core.documents import Document

from app.db.chunk_table import ChunkTable
from app.db.config import DatabaseSettings
from app.ingest import pipeline
from app.ingest.document import ListedDocument


class FakeWorld:
    def __init__(self):
        self.counts = {"A": 120, "B": 130}
        self.parsed = []
        self.marked = []
        self.batches = []
        self.saved = []
        self.prepared = []
        self.database_error = None
        self.failing_batch = None

    def load_documents(self, manifest):
        return [ListedDocument(file=Path(f"{s}.pdf"), source=s) for s in self.counts]

    def prepare_database(self, settings):
        if self.database_error:
            raise self.database_error
        self.prepared.append(settings)

    def parse_document(self, file):
        self.parsed.append(file.name)
        return file.stem

    def mark_page_furniture(self, document):
        self.marked.append(document)

    def chunk_document(self, document, source):
        assert document == source
        return [
            Document(id=f"{source}:{i}", page_content=f"{source} {i}")
            for i in range(self.counts[source])
        ]

    def embed_documents(self, texts):
        if len(self.batches) == self.failing_batch:
            raise ConnectionError("model is down")
        self.batches.append(len(texts))
        return [vector_for(text) for text in texts]

    def save_chunks(self, *args):
        self.saved.append(args)


def vector_for(text):
    source, number = text.split()
    return [float(ord(source)), float(number)]


@pytest.fixture
def db_settings():
    return DatabaseSettings(_env_file=None, password="secret")


@pytest.fixture
def world(monkeypatch, make_settings, db_settings):
    world = FakeWorld()
    settings = make_settings()
    monkeypatch.setattr(pipeline, "get_settings", lambda: settings)
    monkeypatch.setattr(pipeline, "get_database_settings", lambda: db_settings)
    monkeypatch.setattr(pipeline, "get_embeddings", lambda settings: world)
    for name in (
        "load_documents",
        "prepare_database",
        "parse_document",
        "mark_page_furniture",
        "chunk_document",
        "save_chunks",
    ):
        monkeypatch.setattr(pipeline, name, getattr(world, name))
    return world


def test_saves_all_chunks_with_their_own_vectors(world, db_settings):
    pipeline.main()
    assert world.prepared == [db_settings]
    assert world.marked == ["A", "B"]
    assert world.batches == [100, 100, 50]
    [(saved_settings, table, chunks, vectors)] = world.saved
    assert saved_settings is db_settings
    assert table == ChunkTable("embedding-model")
    assert [chunk.id for chunk in chunks] == [
        f"{source}:{i}" for source, count in world.counts.items() for i in range(count)
    ]
    assert vectors == [vector_for(chunk.page_content) for chunk in chunks]


def test_document_without_text_stops_before_saving(world):
    world.counts["B"] = 0
    with pytest.raises(ValueError, match=r"B\.pdf"):
        pipeline.main()
    assert world.batches == []
    assert world.saved == []


@pytest.mark.parametrize("failing_batch", [0, 2])
def test_model_failure_stops_before_saving(world, failing_batch):
    world.failing_batch = failing_batch
    with pytest.raises(ConnectionError, match="model is down"):
        pipeline.main()
    assert len(world.batches) == failing_batch
    assert world.saved == []


def test_database_failure_stops_before_reading_pdfs(world):
    world.database_error = ConnectionError("database is down")
    with pytest.raises(ConnectionError, match="database is down"):
        pipeline.main()
    assert world.parsed == []
    assert world.saved == []
