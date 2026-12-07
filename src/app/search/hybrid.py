from langchain_core.documents import Document

from app.db.config import DatabaseSettings
from app.search.rrf import rrf
from app.search.text import search_by_text
from app.search.vector import search_by_vector

CANDIDATES = 20
MIN_MATCH = 0.5


def hybrid_search(
    settings: DatabaseSettings,
    embedding_model: str,
    query: str,
    vector: list[float],
    limit: int = 5,
    max_distance: float | None = None,
) -> list[Document]:
    """Return the chunks closest by meaning and by words together, best first.

    Vector candidates farther than `max_distance` and word candidates with
    less than MIN_MATCH of the query word stems are left out, so the list may
    be empty.

    Raises:
        psycopg.errors.UndefinedTable: Nothing is indexed for this model yet.
    """
    by_vector = search_by_vector(
        settings, embedding_model, vector, limit=CANDIDATES, max_distance=max_distance
    )
    by_text = search_by_text(
        settings, embedding_model, query, limit=CANDIDATES, min_match=MIN_MATCH
    )
    return rrf(by_vector, by_text, limit=limit)
