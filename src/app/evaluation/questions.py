import json
from pathlib import Path

QUESTIONS = Path("eval/questions_docs.jsonl")
NO_PAGES = ("no_answer", "off_topic")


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
