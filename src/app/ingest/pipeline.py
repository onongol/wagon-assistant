import argparse
import logging

from app.config import get_settings
from app.db.config import get_database_settings
from app.db.connect import prepare_database
from app.indexing.sync import sync_index
from app.ingest.chunker import build_chunker
from app.ingest.document import MANIFEST, load_documents
from app.llm import get_embeddings

logger = logging.getLogger(__name__)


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
        build_chunker(docs),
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
