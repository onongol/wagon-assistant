from pathlib import Path

import pytest

from app.db.config import DatabaseSettings
from app.ingest import source as source_module
from app.ingest.document import ListedDocument
from app.ingest.source import ingest_source


@pytest.fixture
def db_settings():
    return DatabaseSettings(_env_file=None, password="secret")


@pytest.fixture
def synced(monkeypatch, make_settings, db_settings):
    calls = []
    docs = [
        ListedDocument(file=Path("a.pdf"), source="ПР НК В.1"),
        ListedDocument(file=Path("b.pdf"), source="ЦВ-944"),
    ]
    replacements = {
        "get_settings": make_settings,
        "get_database_settings": lambda: db_settings,
        "load_documents": lambda manifest: docs,
        "prepare_database": lambda settings: calls.append("prepare_database"),
        "build_chunker": lambda docs: "chunker",
        "get_embeddings": lambda settings: "embeddings",
        "sync_source": lambda **kwargs: calls.append(kwargs),
    }
    for name, replacement in replacements.items():
        monkeypatch.setattr(source_module, name, replacement)
    return calls


def test_syncs_only_the_given_source(synced, db_settings):
    ingest_source("ЦВ-944")
    assert synced == [
        "prepare_database",
        {
            "db_settings": db_settings,
            "embedding_model": "embedding-model",
            "source": "ЦВ-944",
            "chunk": "chunker",
            "embeddings": "embeddings",
        },
    ]


def test_unlisted_source_raises_before_touching_the_database(synced):
    with pytest.raises(ValueError, match="ЦВ-1 is not listed"):
        ingest_source("ЦВ-1")
    assert synced == []
