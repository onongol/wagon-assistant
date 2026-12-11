from langchain_core.documents import Document

from app.db.config import DatabaseSettings
from app.search.clause import find_clause_number, search_by_clause
from app.search.rrf import rrf
from app.search.text import search_by_text
from app.search.vector import search_by_vector

CANDIDATES = 20
MIN_MATCH = 0.5


def order_sources_by_rank(
    chunks: list[Document], ranked: list[Document]
) -> list[Document]:
    """Order `chunks` by where their source first shows up in `ranked`.

    Chunks of one source keep their order; sources missing from `ranked` go last.
    """
    source_place: dict[str, int] = {}
    for place, doc in enumerate(ranked):
        source_place.setdefault(doc.metadata.get("source"), place)

    return sorted(
        chunks,
        key=lambda doc: source_place.get(doc.metadata.get("source"), len(ranked)),
    )


def pin_first(
    pinned: list[Document], ranked: list[Document], limit: int
) -> list[Document]:
    """Put `pinned` ahead of `ranked`, drop repeats from `ranked`, keep `limit`."""
    pinned_ids = {doc.id for doc in pinned}
    rest = [doc for doc in ranked if doc.id not in pinned_ids]

    return [*pinned, *rest][:limit]


def hybrid_search(
    settings: DatabaseSettings,
    embedding_model: str,
    query: str,
    vector: list[float],
    limit: int = 5,
    max_distance: float | None = None,
) -> list[Document]:
    """Return the chunks closest by meaning and by words, best first.

    Chunks with the clause the query names ("п. 2.8.3") come first; when several
    documents have that clause, the one ranked higher by meaning and words wins.
    The list may be empty.

    Raises:
        psycopg.errors.UndefinedTable: Nothing is indexed for this model yet.
    """
    clause = find_clause_number(query)
    by_clause = (
        search_by_clause(settings, embedding_model, clause, limit) if clause else []
    )
    by_vector = search_by_vector(
        settings, embedding_model, vector, limit=CANDIDATES, max_distance=max_distance
    )
    by_text = search_by_text(
        settings, embedding_model, query, limit=CANDIDATES, min_match=MIN_MATCH
    )
    ranked = rrf(by_vector, by_text, limit=CANDIDATES)

    return pin_first(order_sources_by_rank(by_clause, ranked), ranked, limit)
