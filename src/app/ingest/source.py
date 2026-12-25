from app.db.config import get_database_settings
from app.db.connect import prepare_database
from app.indexing.sync import sync_source
from app.ingest.chunker import build_chunker
from app.ingest.document import MANIFEST, load_documents
from app.llm.config import get_settings
from app.llm.models import get_embeddings


def ingest_source(source: str) -> None:
    """Index one document of the manifest."""
    settings = get_settings()
    db_settings = get_database_settings()
    docs = load_documents(MANIFEST)
    if source not in {doc.source for doc in docs}:
        raise ValueError(f"{source} is not listed in {MANIFEST}")

    prepare_database(db_settings)
    sync_source(
        db_settings=db_settings,
        embedding_model=settings.embedding_model,
        source=source,
        chunk=build_chunker(docs),
        embeddings=get_embeddings(settings),
    )
