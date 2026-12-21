import argparse
import logging
from pathlib import Path

from langchain_core.documents import Document

from app.config import get_settings
from app.db.config import get_database_settings
from app.db.connect import prepare_database
from app.indexing.sync import Chunker, sync_index
from app.ingest.chunk import chunk_document
from app.ingest.document import ListedDocument, load_documents
from app.ingest.furniture import mark_page_furniture
from app.ingest.parse import parse_document
from app.llm import get_embeddings

MANIFEST = Path("data/docs/documents.jsonl")

logger = logging.getLogger(__name__)


def _chunker(docs: list[ListedDocument]) -> Chunker:
    files = {doc.source: doc.file for doc in docs}

    def chunk(source: str) -> list[Document]:
        document = parse_document(files[source])
        mark_page_furniture(document)
        return chunk_document(document, source)

    return chunk


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Index the listed documents.")
    parser.add_argument(
        "--full",
        action="store_true",
        help="drop the index and rebuild it from scratch",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    settings = get_settings()
    db_settings = get_database_settings()
    docs = load_documents(MANIFEST)

    prepare_database(db_settings)
    report = sync_index(
        db_settings,
        settings.embedding_model,
        [doc.source for doc in docs],
        _chunker(docs),
        get_embeddings(settings),
        full=args.full,
    )
    logger.info(
        "Added %d, updated %d, deleted %d, skipped %d; embedded %d chunks",
        report.added,
        report.updated,
        report.deleted,
        report.skipped,
        report.embedded,
    )


if __name__ == "__main__":
    main()
