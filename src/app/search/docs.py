from langchain_core.documents import Document

from app.db.chunk_table import ChunkTable
from app.db.config import DatabaseSettings
from app.llm.config import Settings
from app.llm.models import get_embeddings
from app.search.hybrid import hybrid_search
from app.search.rows import connect_read_only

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
    vector = get_embeddings(settings).embed_query(query)
    with connect_read_only(db_settings) as conn:
        return hybrid_search(
            conn,
            ChunkTable(settings.embedding_model),
            query,
            vector,
            limit=limit,
            max_distance=settings.search_max_distance_docs,
            source=document,
        )
