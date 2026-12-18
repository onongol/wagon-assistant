from collections import defaultdict

from langchain_core.documents import Document

from app.config import get_settings
from app.db.config import get_database_settings
from app.evaluation.questions import QUESTIONS, load_questions
from app.search.docs import DOCS_LIMIT, search_documentation
from app.search.sources import Source, source_of

HITS_AT = (DOCS_LIMIT, 20)
LIMIT = max(HITS_AT)
TOTAL = "всего"


def first_hit(chunks: list[Document], target: Source) -> int | None:
    """Return the 1-based place of the first chunk on a reference page, if any."""
    return next(
        (
            place
            for place, chunk in enumerate(chunks, start=1)
            if source_of(chunk).overlaps(target)
        ),
        None,
    )


def score(ranks: list[int | None]) -> dict[str, float]:
    """Return hit@k for every k in `HITS_AT` and MRR; a miss counts as 0 in MRR."""
    count = len(ranks)
    hits = {
        f"hit@{k}": sum(r is not None and r <= k for r in ranks) / count
        for k in HITS_AT
    }
    return {
        "questions": count,
        **hits,
        "MRR": sum(1 / r for r in ranks if r is not None) / count,
    }


def score_groups(groups: dict[str, list[int | None]]) -> dict[str, dict[str, float]]:
    """Score each group in name order, then all of them together as `TOTAL`."""
    rows = {name: score(groups[name]) for name in sorted(groups)}
    rows[TOTAL] = score([rank for ranks in groups.values() for rank in ranks])

    return rows


def cell(column: str, value: float, width: int) -> str:
    if column == "questions":
        return f"{value:>{width}}"
    if column == "MRR":
        return f"{value:>{width}.3f}"
    return f"{value:>{width}.2f}"


def print_table(title: str, rows: dict[str, dict[str, float]]) -> None:
    columns = list(next(iter(rows.values())))
    widths = {column: max(len(column), 5) for column in columns}
    width = max(len(title), *(len(name) for name in rows))
    print(f"{title:<{width}}" + "".join(f"  {c:>{widths[c]}}" for c in columns))
    for name, row in rows.items():
        values = "".join(f"  {cell(c, row[c], widths[c])}" for c in columns)
        print(f"{name:<{width}}{values}")


def main() -> None:
    """Run every question through hybrid search and print hit@k and MRR.

    Only search is measured, through the same `search_documentation` as `search_docs`.
    A chunk counts as found if its pages overlap the reference pages.
    """
    settings = get_settings()
    db_settings = get_database_settings()

    by_kind: dict[str, list[int | None]] = defaultdict(list)
    for q in load_questions(QUESTIONS):
        chunks = search_documentation(settings, db_settings, q.question, limit=LIMIT)
        by_kind[q.kind].append(first_hit(chunks, q.target))

    print_table("kind", score_groups(by_kind))


if __name__ == "__main__":
    main()
