from langchain_core.documents import Document

RRF_K = 60


def rrf(*rankings: list[Document], limit: int) -> list[Document]:
    """Merge rankings by Reciprocal Rank Fusion, best first.

    Each chunk scores the sum of 1 / (RRF_K + place) over the rankings it is
    in; the score goes to `rrf` in the metadata. A chunk found in several
    rankings keeps the metadata of all of them.
    """
    scores: dict[str, float] = {}
    metadata: dict[str, dict] = {}
    texts: dict[str, str] = {}

    for ranking in rankings:
        for place, chunk in enumerate(ranking, 1):
            scores[chunk.id] = scores.get(chunk.id, 0.0) + 1 / (RRF_K + place)
            metadata.setdefault(chunk.id, {}).update(chunk.metadata)
            texts[chunk.id] = chunk.page_content

    best = sorted(scores, key=scores.__getitem__, reverse=True)[:limit]

    return [
        Document(
            id=chunk_id,
            page_content=texts[chunk_id],
            metadata={**metadata[chunk_id], "rrf": scores[chunk_id]},
        )
        for chunk_id in best
    ]
