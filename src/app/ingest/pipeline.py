import logging
from pathlib import Path

from app.config import get_settings
from app.db.chunk_table import ChunkTable
from app.db.config import get_database_settings
from app.db.connect import prepare_database
from app.ingest.chunk import chunk_document
from app.ingest.db_save import save_chunks
from app.ingest.document import load_documents
from app.ingest.furniture import mark_page_furniture
from app.ingest.parse import parse_document
from app.llm import get_embeddings

MANIFEST = Path("data/docs/documents.jsonl")
BATCH_SIZE = 100

logger = logging.getLogger(__name__)


def main() -> None:
    """Parse, chunk and embed all listed documents, then replace the index.

    The stored index is replaced only after every vector is ready.

    Raises:
        ValueError: A document has no chunks to index.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    settings = get_settings()
    db_settings = get_database_settings()
    docs = load_documents(MANIFEST)

    prepare_database(db_settings)

    chunks = []
    for doc in docs:
        document = parse_document(doc.file)
        mark_page_furniture(document)
        parsed = chunk_document(document, doc.source)
        if not parsed:
            raise ValueError(f"No text found in {doc.file}")
        logger.info("%s: %d chunks", doc.source, len(parsed))
        chunks += parsed

    embeddings = get_embeddings(settings)
    texts = [chunk.page_content for chunk in chunks]
    vectors = []
    for start in range(0, len(texts), BATCH_SIZE):
        vectors += embeddings.embed_documents(texts[start : start + BATCH_SIZE])
        logger.info("Embedded %d/%d chunks", len(vectors), len(texts))

    save_chunks(db_settings, ChunkTable(settings.embedding_model), chunks, vectors)

    logger.info("Indexed %d chunks", len(chunks))


if __name__ == "__main__":
    main()
