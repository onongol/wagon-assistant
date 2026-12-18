from app.search.docs import DOCS_LIMIT

HITS_AT = (DOCS_LIMIT, 20)
LIMIT = max(HITS_AT)
TOTAL = "всего"


def score(ranks: list[int | None]) -> dict[str, float]:
    """Return hit@k for every k in `HITS_AT` and MRR; a miss counts as 0 in MRR.

    Without questions every metric is 0.
    """
    count = len(ranks) or 1
    hits = {
        f"hit@{k}": sum(r is not None and r <= k for r in ranks) / count
        for k in HITS_AT
    }
    return {
        "questions": len(ranks),
        **hits,
        "MRR": sum(1 / r for r in ranks if r is not None) / count,
    }


def score_groups(groups: dict[str, list[int | None]]) -> dict[str, dict[str, float]]:
    """Score each group in name order, then all of them together as `TOTAL`."""
    rows = {name: score(groups[name]) for name in sorted(groups)}
    rows[TOTAL] = score([rank for ranks in groups.values() for rank in ranks])

    return rows
