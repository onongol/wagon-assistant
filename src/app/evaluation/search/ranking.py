from collections import defaultdict
from collections.abc import Callable, Iterable

from langchain_core.documents import Document

from app.evaluation.questions import Question
from app.search.sources import Source, source_of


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
