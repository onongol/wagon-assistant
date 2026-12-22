import logging
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.db.config import DatabaseSettings
from app.db.connect import connect
from app.db.index_store import IndexStore
from app.indexing.chunk_ids import chunks_hash
from app.indexing.embed import embed_batched

PROBE_TEXT = "размерность"

type Chunker = Callable[[str], list[Document]]

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SyncReport:
    added: int = 0
    updated: int = 0
    deleted: int = 0
    skipped: int = 0
    embedded: int = 0


def sync_index(
    db_settings: DatabaseSettings,
    embedding_model: str,
    sources: list[str],
    chunk: Chunker,
    embeddings: Embeddings,
    *,
    full: bool = False,
) -> SyncReport:
    """Bring the index in line with the listed sources.

    Unchanged sources are skipped, changed ones are replaced in one
    transaction each, and indexed sources missing from the list are deleted
    only after every listed source is indexed. Creating the tables calls
    `embeddings.embed_query` once to learn the vector size. With `full`, the
    tables are recreated empty and every source is indexed again: search
    sees a partial index until the run ends, and after a failure until the
    next full run.

    Raises:
        IngestRunningError: Another ingest holds the lock.
        SchemaMismatchError: The stored tables differ from the schema.
        ValueError: No sources, repeated sources, or a source has no chunks.
    """
    if not sources:
        raise ValueError("No sources to index")
    repeated = [source for source, n in Counter(sources).items() if n > 1]
    if repeated:
        raise ValueError(f"Repeated sources in the list: {repeated}")

    added = updated = skipped = embedded = deleted = 0
    with connect(db_settings) as conn:
        conn.autocommit = True
        store = IndexStore(conn, embedding_model)
        store.lock()
        store.prepare(lambda: len(embeddings.embed_query(PROBE_TEXT)), rebuild=full)

        indexed = store.indexed()
        for source in sources:
            chunks = chunk(source)
            if not chunks:
                raise ValueError(f"No text found in {source}")
            if not _sync_source(store, source, chunks, embeddings, indexed):
                skipped += 1
                continue
            embedded += len(chunks)
            if source in indexed:
                updated += 1
            else:
                added += 1

        for source in sorted(indexed.keys() - set(sources)):
            store.delete(source)
            deleted += 1
            logger.info("%s: deleted", source)

    return SyncReport(
        added=added,
        updated=updated,
        deleted=deleted,
        skipped=skipped,
        embedded=embedded,
    )


def _sync_source(
    store: IndexStore,
    source: str,
    chunks: list[Document],
    embeddings: Embeddings,
    indexed: dict[str, str],
) -> bool:
    digest = chunks_hash(chunks)
    if indexed.get(source) == digest:
        logger.info("%s: unchanged", source)
        return False

    texts = [chunk.page_content for chunk in chunks]
    vectors = embed_batched(embeddings, texts, label=source)
    store.replace(source, chunks, vectors, digest)
    logger.info("%s: %d chunks indexed", source, len(chunks))
    return True
