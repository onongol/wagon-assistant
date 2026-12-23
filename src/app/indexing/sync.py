import logging
from collections import Counter
from collections.abc import Callable, Sequence
from functools import partial

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.db.config import DatabaseSettings
from app.db.index_store import IndexStore
from app.db.open_store import open_store
from app.indexing.chunk_ids import chunks_hash
from app.indexing.embed import embed_batched
from app.indexing.report import SourceResult, SourceStatus, SyncReport

PROBE_TEXT = "размерность"

type Chunker = Callable[[str], list[Document]]

logger = logging.getLogger(__name__)


def sync_index(
    db_settings: DatabaseSettings,
    embedding_model: str,
    sources: list[str],
    chunk: Chunker,
    embeddings: Embeddings,
    *,
    full: bool = False,
) -> SyncReport:
    """Index new and changed sources, then delete the ones not listed.

    `full` recreates the tables first, so search sees a partial index until
    the run ends.
    """
    _check_sources(sources)
    dimensions = partial(_vector_size, embeddings)
    with open_store(db_settings, embedding_model, dimensions, rebuild=full) as store:
        indexed = store.indexed()
        results = []
        for source in sources:
            chunks = _chunk_source(chunk, source)
            stored_hash = indexed.get(source)
            results.append(_sync_source(store, source, chunks, embeddings, stored_hash))

        unlisted = sorted(indexed.keys() - set(sources))
        _delete_sources(store, unlisted)
    return SyncReport.from_results(results, deleted=len(unlisted))


def sync_source(
    db_settings: DatabaseSettings,
    embedding_model: str,
    source: str,
    chunk: Chunker,
    embeddings: Embeddings,
) -> None:
    """Index one source and leave the others as they are."""
    dimensions = partial(_vector_size, embeddings)
    with open_store(db_settings, embedding_model, dimensions) as store:
        stored_hash = store.indexed().get(source)
        chunks = _chunk_source(chunk, source)
        _sync_source(store, source, chunks, embeddings, stored_hash)


def _check_sources(sources: Sequence[str]) -> None:
    if not sources:
        raise ValueError("No sources to index")
    repeated = [source for source, n in Counter(sources).items() if n > 1]
    if repeated:
        raise ValueError(f"Repeated sources in the list: {repeated}")


def _vector_size(embeddings: Embeddings) -> int:
    return len(embeddings.embed_query(PROBE_TEXT))


def _chunk_source(chunk: Chunker, source: str) -> list[Document]:
    chunks = chunk(source)
    if not chunks:
        raise ValueError(f"No text found in {source}")
    return chunks


def _sync_source(
    store: IndexStore,
    source: str,
    chunks: list[Document],
    embeddings: Embeddings,
    stored_hash: str | None,
) -> SourceResult:
    digest = chunks_hash(chunks)
    if stored_hash == digest:
        logger.info("%s: skipped, unchanged", source)
        return SourceResult(SourceStatus.SKIPPED)

    texts = [chunk.page_content for chunk in chunks]
    vectors = embed_batched(embeddings, texts, label=source)
    store.replace(source, chunks, vectors, digest)
    status = SourceStatus.ADDED if stored_hash is None else SourceStatus.UPDATED
    logger.info("%s: %s, %d chunks indexed", source, status, len(chunks))
    return SourceResult(status, embedded=len(chunks))


def _delete_sources(store: IndexStore, sources: Sequence[str]) -> None:
    for source in sources:
        store.delete(source)
        logger.info("%s: deleted", source)
