import json
import random
from dataclasses import dataclass
from pathlib import Path

from app.search.sources import Source

QUESTIONS = Path("eval/questions_docs.jsonl")
NO_PAGES = ("no_answer", "off_topic")
SEED = 42


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    kind: str
    source: str
    page: int
    page_end: int
    model: str
    position: int

    @property
    def target(self) -> Source:
        return Source(document=self.source, page=self.page, page_end=self.page_end)


def load_questions(path: Path) -> list[Question]:
    """Return the questions that have reference pages, each with a `kind`.

    Questions without a kind are `human` if a person wrote them, else `easy`.
    """
    with path.open(encoding="utf-8") as file:
        records = [json.loads(line) for line in file]
    records = [r for r in records if r.get("kind") not in NO_PAGES]
    for r in records:
        r.setdefault("kind", "human" if r["model"] == "human" else "easy")

    return [Question(**r) for r in records]


def pick(questions: list[Question], limit: int | None) -> list[Question]:
    """Return all questions, or a sample of `limit` that is the same on every run."""
    if limit is None or limit >= len(questions):
        return questions
    return random.Random(SEED).sample(questions, limit)
