import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.search.sources import Source

QUESTIONS = Path("eval/questions_docs.jsonl")
NO_ANSWER = "no_answer"
NO_PAGES = (NO_ANSWER, "off_topic")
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


@dataclass(frozen=True)
class NoAnswerQuestion:
    question: str
    kind: str
    id: str = ""
    target: None = None


def _read_records(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def _has_pages(record: dict[str, Any]) -> bool:
    return record.get("kind") not in NO_PAGES


def _kind(record: dict[str, Any]) -> str:
    """Return the kind; without one, `human` if a person wrote it, else `easy`."""
    default = "human" if record["model"] == "human" else "easy"
    return record.get("kind", default)


def load_questions(path: Path) -> list[Question]:
    """Return the questions that have reference pages, each with a `kind`."""
    return [
        Question(**{**r, "kind": _kind(r)})
        for r in _read_records(path)
        if _has_pages(r)
    ]


def load_no_answer_questions(path: Path) -> list[NoAnswerQuestion]:
    """Return the questions the docs do not answer, off-topic ones included."""
    return [
        NoAnswerQuestion(question=r["question"], kind=r["kind"])
        for r in _read_records(path)
        if not _has_pages(r)
    ]


def pick(questions: list[Question], limit: int | None) -> list[Question]:
    """Return all questions, or a sample of `limit` that is the same on every run."""
    if limit is None or limit >= len(questions):
        return questions
    return random.Random(SEED).sample(questions, limit)
