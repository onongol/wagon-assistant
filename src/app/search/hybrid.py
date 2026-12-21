import re

from langchain_core.documents import Document

from app.db.chunk_table import ChunkTable
from app.indexing.chunk_fields import SOURCE
from app.search.clause import search_by_clause
from app.search.rows import ReadConnection
from app.search.rrf import rrf
from app.search.text import search_by_text
from app.search.vector import search_by_vector

CANDIDATES = 20
MIN_MATCH = 0.5
CLAUSE_IN_QUERY = re.compile(r"\b(?:пункт\w*|пп?\.?)\s*(\d+(?:\.\d+)+)", re.IGNORECASE)


def find_clause_number(query: str) -> str | None:
    """Return the clause number the query names ("п. 2.8.3" -> "2.8.3"), if any."""
    match = CLAUSE_IN_QUERY.search(query)

    return match.group(1) if match else None


def order_sources_by_rank(
    chunks: list[Document], ranked: list[Document]
) -> list[Document]:
    """Order `chunks` by where their source first shows up in `ranked`.

    Chunks of one source keep their order; sources missing from `ranked` go last.
    """
    source_place: dict[str, int] = {}
    for place, doc in enumerate(ranked):
        source_place.setdefault(doc.metadata.get(SOURCE), place)

    return sorted(
        chunks,
        key=lambda doc: source_place.get(doc.metadata.get(SOURCE), len(ranked)),
    )


def pin_first(
    pinned: list[Document], ranked: list[Document], limit: int
) -> list[Document]:
    """Put `pinned` ahead of `ranked`, drop repeats from `ranked`, keep `limit`."""
    pinned_ids = {doc.id for doc in pinned}
    rest = [doc for doc in ranked if doc.id not in pinned_ids]

    return [*pinned, *rest][:limit]


def hybrid_search(
    conn: ReadConnection,
    table: ChunkTable,
    query: str,
    vector: list[float],
    *,
    limit: int = 5,
    max_distance: float | None = None,
    source: str | None = None,
) -> list[Document]:
    """Return the chunks closest by meaning and by words, best first.

    Chunks with the clause the query names ("п. 2.8.3") come first; when several
    documents have that clause, the one ranked higher by meaning and words wins.
    With `source`, only documents whose name contains it are searched.
    The list may be empty.

    Raises:
        psycopg.errors.UndefinedTable: Nothing is indexed for this model yet.
        psycopg.errors.UndefinedColumn: The table was indexed before the stems
            column existed; index the documents again.
    """
    clause = find_clause_number(query)
    by_clause = (
        search_by_clause(
            conn,
            table,
            clause,
            limit=limit,
            source=source,
        )
        if clause
        else []
    )
    by_vector = search_by_vector(
        conn,
        table,
        vector,
        limit=CANDIDATES,
        max_distance=max_distance,
        source=source,
    )
    by_text = search_by_text(
        conn,
        table,
        query,
        limit=CANDIDATES,
        min_match=MIN_MATCH,
        source=source,
    )
    ranked = rrf(by_vector, by_text, limit=CANDIDATES)

    return pin_first(order_sources_by_rank(by_clause, ranked), ranked, limit)
