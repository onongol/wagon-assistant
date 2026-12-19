from langchain_core.documents import Document

from app.config import Settings
from app.db.chunk_table import ChunkTable
from app.db.config import DatabaseSettings
from app.llm import get_embeddings
from app.search.hybrid import hybrid_search

DOCS_LIMIT = 5


def search_documentation(
    settings: Settings,
    db_settings: DatabaseSettings,
    query: str,
    *,
    document: str | None = None,
    limit: int = DOCS_LIMIT,
) -> list[Document]:
    """Search the docs as the agent's `search_docs` tool does.

    The embedding model and the distance threshold come from `settings`, so the
    search evaluation measures what the agent sees.
    """
    return hybrid_search(
        db_settings,
        ChunkTable(settings.embedding_model),
        query,
        get_embeddings(settings).embed_query(query),
        limit=limit,
        max_distance=settings.search_max_distance_docs,
        source=document,
    )
