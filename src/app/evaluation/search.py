import json
from collections import defaultdict
from pathlib import Path

from langchain_core.documents import Document

from app.config import get_settings
from app.db.config import get_database_settings
from app.llm import get_embeddings
from app.search.hybrid import hybrid_search

QUESTIONS = Path("eval/questions_docs.jsonl")
LIMIT = 20
NO_PAGES = ("no_answer", "off_topic")
TOTAL = "всего"


def load_questions(path: Path) -> list[dict]:
    """Return the questions that have reference pages, each with a `kind`.

    Questions without a kind are `human` if a person wrote them, else `easy`.
    """
    with path.open(encoding="utf-8") as file:
        questions = [json.loads(line) for line in file]
    questions = [q for q in questions if q.get("kind") not in NO_PAGES]
    for q in questions:
        q.setdefault("kind", "human" if q["model"] == "human" else "easy")

    return questions


def overlaps(chunk: Document, question: dict) -> bool:
    meta = chunk.metadata
    return (
        meta["source"] == question["source"]
        and meta["page"] <= question["page_end"]
        and meta["page_end"] >= question["page"]
    )


def first_hit(chunks: list[Document], question: dict) -> int | None:
    """Return the 1-based place of the first chunk on a reference page, if any."""
    return next(
        (
            place
            for place, chunk in enumerate(chunks, start=1)
            if overlaps(chunk, question)
        ),
        None,
    )


def score(ranks: list[int | None]) -> dict[str, float]:
    """Return hit@5, hit@20 and MRR; a miss counts as 0 in MRR."""
    count = len(ranks)
    return {
        "questions": count,
        "hit@5": sum(r is not None and r <= 5 for r in ranks) / count,
        "hit@20": sum(r is not None for r in ranks) / count,
        "MRR": sum(1 / r for r in ranks if r is not None) / count,
    }


def score_groups(groups: dict[str, list[int | None]]) -> dict[str, dict[str, float]]:
    """Score each group in name order, then all of them together as `TOTAL`."""
    rows = {name: score(groups[name]) for name in sorted(groups)}
    rows[TOTAL] = score([rank for ranks in groups.values() for rank in ranks])

    return rows


def print_table(title: str, rows: dict[str, dict[str, float]]) -> None:
    width = max(len(title), *(len(name) for name in rows))
    print(f"{title:<{width}}  questions  hit@5  hit@20    MRR")
    for name, row in rows.items():
        print(
            f"{name:<{width}}  {row['questions']:>9}  {row['hit@5']:>5.2f}"
            f"  {row['hit@20']:>6.2f}  {row['MRR']:>5.3f}"
        )


def main() -> None:
    """Run every question through hybrid search and print hit@5, hit@20, MRR.

    Only search is measured, with the same distance threshold `search_docs` uses.
    A chunk counts as found if its pages overlap the reference pages.
    """
    settings = get_settings()
    db_settings = get_database_settings()
    embeddings = get_embeddings(settings)

    by_kind: dict[str, list[int | None]] = defaultdict(list)
    for q in load_questions(QUESTIONS):
        chunks = hybrid_search(
            db_settings,
            settings.embedding_model,
            q["question"],
            embeddings.embed_query(q["question"]),
            limit=LIMIT,
            max_distance=settings.search_max_distance_docs,
        )
        by_kind[q["kind"]].append(first_hit(chunks, q))

    print_table("kind", score_groups(by_kind))


if __name__ == "__main__":
    main()
