import uuid

import pytest
from langchain_core.documents import Document
from psycopg import sql

from app.db.chunk_table import ChunkTable, SchemaMismatchError
from app.db.connect import connect
from app.db.index_store import IngestRunningError
from app.db.source_table import SourceTable
from app.indexing.chunk_ids import make_chunk_id
from app.indexing.report import SyncReport
from app.indexing.sync import sync_index, sync_source

pytestmark = pytest.mark.integration


class FakeEmbeddings:
    def __init__(self, fail_on=None):
        self.calls = 0
        self.fail_on = fail_on

    def _call(self):
        self.calls += 1
        if self.calls == self.fail_on:
            raise ConnectionError("model is down")

    def embed_query(self, text):
        self._call()
        return [1.0, 0.0, 0.0]

    def embed_documents(self, texts):
        self._call()
        return [[float(len(text)), 1.0, 0.0] for text in texts]


class FakeChunker:
    def __init__(self, docs):
        self.docs = docs

    def __call__(self, source):
        return [
            make_chunk(source, position, text, page)
            for position, (text, page) in enumerate(self.docs[source])
        ]


def make_chunk(source, position, text, page):
    return Document(
        id=make_chunk_id(source, text),
        page_content=text,
        metadata={
            "source": source,
            "position": position,
            "section": "Раздел 2 / Осмотр",
            "page": page,
            "page_end": page + 1,
            "clauses": ["3.2.1"],
        },
    )


@pytest.fixture
def new_model(settings):
    models = []

    def create():
        models.append(f"test-{uuid.uuid4().hex}")
        return models[-1]

    yield create
    with connect(settings) as conn:
        conn.autocommit = True
        for model in models:
            ChunkTable(model).drop(conn)
            SourceTable(model).drop(conn)


@pytest.fixture
def model(new_model):
    return new_model()


@pytest.fixture
def chunker():
    return FakeChunker(
        {
            "ПР НК В.1": [("Осмотр колёсных пар", 3), ("Обточка", 5)],
            "ЦВ-944": [("Автосцепка", 7)],
        }
    )


def sync(settings, model, chunker, embeddings=None, sources=None, *, full=False):
    return sync_index(
        settings,
        model,
        list(chunker.docs) if sources is None else sources,
        chunker,
        embeddings or FakeEmbeddings(),
        full=full,
    )


def sync_one(settings, model, chunker, source, embeddings=None):
    sync_source(settings, model, source, chunker, embeddings or FakeEmbeddings())


def read_rows(settings, model):
    query = sql.SQL(
        "SELECT source, position, section, page, page_end, clauses, content, "
        "embedding::text FROM {} ORDER BY source, position"
    ).format(ChunkTable(model).name)
    with connect(settings) as conn:
        return conn.execute(query).fetchall()


def read_contents(settings, model):
    return [(row[0], row[6], row[3]) for row in read_rows(settings, model)]


def read_registry(settings, model):
    with connect(settings) as conn:
        return SourceTable(model).indexed(conn)


def test_first_run_adds_every_source_and_stores_every_field(settings, model, chunker):
    embeddings = FakeEmbeddings()
    report = sync(settings, model, chunker, embeddings)

    assert report == SyncReport(added=2, embedded=3)
    assert embeddings.calls == 3
    assert read_rows(settings, model)[0] == (
        "ПР НК В.1",
        0,
        "Раздел 2 / Осмотр",
        3,
        4,
        ["3.2.1"],
        "Осмотр колёсных пар",
        "[19,1,0]",
    )
    assert read_registry(settings, model).keys() == {"ПР НК В.1", "ЦВ-944"}


@pytest.mark.parametrize(
    ("method", "option"),
    [
        ("hnsw", "halfvec_cosine_ops"),
        ("bm25", "russian"),
        ("gin", "clauses"),
        ("btree", "(source)"),
    ],
)
def test_first_run_creates_search_indexes(settings, model, chunker, method, option):
    sync(settings, model, chunker)
    with connect(settings) as conn:
        indexes = conn.execute(
            "SELECT pg_get_indexdef(indexrelid) FROM pg_index "
            "WHERE indrelid = %s::regclass",
            (ChunkTable(model).name.as_string(conn),),
        ).fetchall()
    assert any(
        f"USING {method}" in indexdef and option in indexdef for (indexdef,) in indexes
    )


def test_unchanged_sources_are_skipped_without_the_model(settings, model, chunker):
    sync(settings, model, chunker)
    before = read_rows(settings, model)

    embeddings = FakeEmbeddings()
    report = sync(settings, model, chunker, embeddings)

    assert report == SyncReport(skipped=2)
    assert embeddings.calls == 0
    assert read_rows(settings, model) == before


def test_changed_source_is_replaced_and_others_are_kept(settings, model, chunker):
    sync(settings, model, chunker)
    chunker.docs["ПР НК В.1"] = [("Осмотр колёсных пар", 3), ("Наплавка", 6)]

    report = sync(settings, model, chunker)

    assert report == SyncReport(updated=1, skipped=1, embedded=2)
    assert read_contents(settings, model) == [
        ("ПР НК В.1", "Осмотр колёсных пар", 3),
        ("ПР НК В.1", "Наплавка", 6),
        ("ЦВ-944", "Автосцепка", 7),
    ]


def test_moved_page_with_the_same_text_replaces_the_source(settings, model, chunker):
    sync(settings, model, chunker)
    chunker.docs["ЦВ-944"] = [("Автосцепка", 8)]

    report = sync(settings, model, chunker)

    assert report == SyncReport(updated=1, skipped=1, embedded=1)
    assert ("ЦВ-944", "Автосцепка", 8) in read_contents(settings, model)


def test_unlisted_source_is_deleted_with_its_chunks(settings, model, chunker):
    sync(settings, model, chunker)

    report = sync(settings, model, chunker, sources=["ПР НК В.1"])

    assert report == SyncReport(deleted=1, skipped=1)
    assert {row[0] for row in read_rows(settings, model)} == {"ПР НК В.1"}
    assert read_registry(settings, model).keys() == {"ПР НК В.1"}


def test_model_failure_keeps_the_old_version_and_unlisted_sources(
    settings, model, chunker
):
    sync(settings, model, chunker)
    before = read_rows(settings, model)
    registry = read_registry(settings, model)
    chunker.docs["ПР НК В.1"] = [("Наплавка", 6)]

    with pytest.raises(ConnectionError, match="model is down"):
        sync(settings, model, chunker, FakeEmbeddings(fail_on=1), ["ПР НК В.1"])

    assert read_rows(settings, model) == before
    assert read_registry(settings, model) == registry


def test_source_without_text_stops_before_deleting(settings, model, chunker):
    sync(settings, model, chunker)
    chunker.docs["ПР НК В.1"] = []

    with pytest.raises(ValueError, match=r"ПР НК В\.1"):
        sync(settings, model, chunker, sources=["ПР НК В.1"])

    assert read_registry(settings, model).keys() == {"ПР НК В.1", "ЦВ-944"}


def test_empty_list_raises_instead_of_deleting_everything(settings, model, chunker):
    sync(settings, model, chunker)
    before = read_rows(settings, model)

    with pytest.raises(ValueError, match="No sources"):
        sync(settings, model, chunker, sources=[])

    assert read_rows(settings, model) == before
    assert read_registry(settings, model).keys() == {"ПР НК В.1", "ЦВ-944"}


def test_repeated_sources_raise_before_touching_the_database(settings, model, chunker):
    embeddings = FakeEmbeddings()
    with pytest.raises(ValueError, match="Repeated"):
        sync(settings, model, chunker, embeddings, ["ЦВ-944", "ЦВ-944"])

    assert embeddings.calls == 0
    with connect(settings) as conn:
        assert not ChunkTable(model).exists(conn)


def test_busy_lock_raises(settings, model, chunker):
    with connect(settings) as conn:
        conn.execute(
            "SELECT pg_advisory_lock(hashtextextended(%s, 0))",
            (ChunkTable(model).name.as_string(conn),),
        )
        with pytest.raises(IngestRunningError):
            sync(settings, model, chunker)


def test_changed_columns_ask_for_reindex(settings, model, chunker):
    sync(settings, model, chunker)
    with connect(settings) as conn:
        conn.execute(
            sql.SQL("ALTER TABLE {} DROP COLUMN stems").format(ChunkTable(model).name)
        )

    with pytest.raises(SchemaMismatchError, match="make reindex"):
        sync(settings, model, chunker)


def test_chunk_table_without_registry_asks_for_reindex(settings, model, chunker):
    with connect(settings) as conn:
        ChunkTable(model).create(conn, dimensions=3)

    with pytest.raises(SchemaMismatchError, match="make reindex"):
        sync(settings, model, chunker)


def test_full_rebuilds_every_source(settings, model, chunker):
    sync(settings, model, chunker)

    embeddings = FakeEmbeddings()
    report = sync(settings, model, chunker, embeddings, full=True)

    assert report == SyncReport(added=2, embedded=3)
    assert embeddings.calls == 3


def test_full_keeps_the_old_index_when_the_model_is_down(settings, model, chunker):
    sync(settings, model, chunker)
    before = read_rows(settings, model)
    registry = read_registry(settings, model)

    with pytest.raises(ConnectionError, match="model is down"):
        sync(settings, model, chunker, FakeEmbeddings(fail_on=1), full=True)

    assert read_rows(settings, model) == before
    assert read_registry(settings, model) == registry


def test_other_model_is_not_affected(settings, model, new_model, chunker):
    sync(settings, model, chunker)
    before = read_rows(settings, model)

    other = new_model()
    sync(settings, other, chunker, sources=["ЦВ-944"])
    sync(settings, other, chunker, sources=["ЦВ-944"], full=True)

    assert read_rows(settings, model) == before


def test_one_source_is_added_to_an_empty_database(settings, model, chunker):
    sync_one(settings, model, chunker, "ЦВ-944")

    assert read_contents(settings, model) == [("ЦВ-944", "Автосцепка", 7)]
    assert read_registry(settings, model).keys() == {"ЦВ-944"}


def test_one_changed_source_is_replaced_and_others_are_kept(settings, model, chunker):
    sync(settings, model, chunker)
    chunker.docs = {"ЦВ-944": [("Поглощающий аппарат", 9)]}

    sync_one(settings, model, chunker, "ЦВ-944")

    assert read_contents(settings, model) == [
        ("ПР НК В.1", "Осмотр колёсных пар", 3),
        ("ПР НК В.1", "Обточка", 5),
        ("ЦВ-944", "Поглощающий аппарат", 9),
    ]
    assert read_registry(settings, model).keys() == {"ПР НК В.1", "ЦВ-944"}


def test_one_source_queued_twice_is_skipped_without_the_model(settings, model, chunker):
    sync_one(settings, model, chunker, "ЦВ-944")
    before = read_rows(settings, model)

    embeddings = FakeEmbeddings()
    sync_one(settings, model, chunker, "ЦВ-944", embeddings)

    assert embeddings.calls == 0
    assert read_rows(settings, model) == before


def test_one_source_is_read_only_under_the_lock(settings, model, chunker):
    read = []

    def chunk(source):
        with pytest.raises(IngestRunningError):
            sync(settings, model, chunker)
        read.append(source)
        return chunker(source)

    sync_one(settings, model, chunk, "ЦВ-944")

    assert read == ["ЦВ-944"]
