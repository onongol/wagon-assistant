import heapq
from collections import defaultdict

from langchain_core.documents import Document

RRF_K = 60
RRF_SCORE_KEY = "rrf"


def rrf_scores(*rankings: list[Document], k: int = RRF_K) -> dict[str, float]:
    """Sum of 1 / (k + place) per chunk id over all rankings."""
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for place, chunk in enumerate(ranking, 1):
            scores[chunk.id] += 1 / (k + place)
    return scores


def merge_by_id(*rankings: list[Document]) -> dict[str, Document]:
    """One copy per chunk id, with metadata of every occurrence merged."""
    merged: dict[str, Document] = {}
    for ranking in rankings:
        for chunk in ranking:
            if chunk.id in merged:
                merged[chunk.id].metadata.update(chunk.metadata)
            else:
                merged[chunk.id] = Document(
                    id=chunk.id,
                    page_content=chunk.page_content,
                    metadata=dict(chunk.metadata),
                )
    return merged


def rrf(*rankings: list[Document], limit: int) -> list[Document]:
    """Merge rankings by Reciprocal Rank Fusion, best first."""
    scores = rrf_scores(*rankings)
    chunks = merge_by_id(*rankings)
    best = heapq.nlargest(limit, scores, key=scores.__getitem__)

    for chunk_id in best:
        chunks[chunk_id].metadata[RRF_SCORE_KEY] = scores[chunk_id]

    return [chunks[chunk_id] for chunk_id in best]
