import logging

from langchain_core.embeddings import Embeddings

BATCH_SIZE = 100

logger = logging.getLogger(__name__)


def embed_batched(
    embeddings: Embeddings, texts: list[str], *, label: str
) -> list[list[float]]:
    vectors: list[list[float]] = []
    for start in range(0, len(texts), BATCH_SIZE):
        vectors += embeddings.embed_documents(texts[start : start + BATCH_SIZE])
        logger.info("%s: embedded %d/%d chunks", label, len(vectors), len(texts))
    return vectors
