import csv
from collections import defaultdict
from collections.abc import Callable, Iterable
from functools import partial
from pathlib import Path

from langchain_core.documents import Document

from app.config import get_settings
from app.db.config import get_database_settings
from app.evaluation.output import output_path
from app.evaluation.questions import QUESTIONS, Question, load_questions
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


def ranks_by_kind(
    questions: Iterable[Question], search: Callable[[str], list[Document]]
) -> dict[str, list[int | None]]:
    """Search for every question and group the places of the first hit by kind."""
    ranks: dict[str, list[int | None]] = defaultdict(list)
    for q in questions:
        ranks[q.kind].append(first_hit(search(q.question), q.target))
    return ranks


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


def write_table(path: Path, title: str, rows: dict[str, dict[str, float]]) -> None:
    """Write one row per group; the columns are the keys `score` returns."""
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [title, *next(iter(rows.values()))]
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows({title: name, **row} for name, row in rows.items())


def main() -> None:
    """Run every question through hybrid search and write hit@k and MRR to a CSV.

    Only search is measured, through the same `search_documentation` as `search_docs`.
    A chunk counts as found if its pages overlap the reference pages.
    """
    settings = get_settings()
    search = partial(
        search_documentation, settings, get_database_settings(), limit=LIMIT
    )
    ranks = ranks_by_kind(load_questions(QUESTIONS), search)

    path = output_path("search-eval", settings.embedding_model)
    write_table(path, "kind", score_groups(ranks))
    print(f"Метрики поиска записаны в {path}")


if __name__ == "__main__":
    main()
