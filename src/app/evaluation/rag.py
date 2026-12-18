import argparse
import asyncio
import csv
import random
import re
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

from langchain_core.messages import BaseMessage, ToolMessage
from langchain_core.runnables import Runnable
from langgraph.errors import GraphRecursionError
from langgraph.graph.state import CompiledStateGraph

from app.agent import STEP_LIMIT_EXCEEDED, open_agent
from app.config import Settings, get_settings
from app.evaluation.questions import QUESTIONS, load_questions
from app.llm import get_chat_model
from app.monitoring.config import get_judge_settings
from app.monitoring.current_turn import current_turn
from app.monitoring.judge import Evaluation, evaluate_answer
from app.monitoring.judge_model import build_judge
from app.search.citations import UNSUPPORTED, CitedAnswer, cite
from app.search.sources import Source, found_sources

REFUSAL = re.compile(
    r"не найден|не нашл|не знаю|нет (?:информации|данных|сведений)", re.IGNORECASE
)
SENTENCE_BREAK = re.compile(r"(?<=[.!?…])\s+|\n+")
BRACKETS = re.compile(r"\[[^\[\]]*\]")
MIN_CYRILLIC = 0.5
SEED = 42
OUTPUT_DIR = Path("data/eval")
VIOLATIONS = ("no_search", "not_russian", "no_chunks", "refused_found", "unsupported")
LIST_COLUMNS = ("sources", "unsupported_citations")
COLUMNS = (
    "id",
    "question",
    "kind",
    "answer",
    "sources",
    "unsupported_citations",
    "searches",
    "found",
    "refused",
    "russian",
    "sentences",
    "citations",
    "hit",
    "retrieved_hit",
    *VIOLATIONS,
    "relevance",
    "explanation",
    "error",
)


def without_citations(text: str) -> str:
    return BRACKETS.sub("", text).replace(UNSUPPORTED, "")


def cyrillic_share(text: str) -> float:
    letters = [ch.lower() for ch in without_citations(text) if ch.isalpha()]
    if not letters:
        return 0.0
    return sum("а" <= ch <= "я" or ch == "ё" for ch in letters) / len(letters)


def count_sentences(text: str) -> int:
    parts = SENTENCE_BREAK.split(without_citations(text))
    return sum(any(ch.isalpha() for ch in part) for part in parts)


def supports(source: Source, citation: Source) -> bool:
    return (
        source.document == citation.document
        and source.page <= citation.page_end
        and citation.page <= source.page_end
    )


def check_answer(
    record: dict, cited: CitedAnswer, searches: Sequence[BaseMessage]
) -> dict:
    target = Source(
        document=record["source"], page=record["page"], page_end=record["page_end"]
    )
    found = found_sources(searches).values()
    return {
        "unsupported_citations": cited.unsupported,
        "searches": len(searches),
        "found": bool(found),
        "refused": bool(REFUSAL.search(cited.text)),
        "russian": cyrillic_share(cited.text) >= MIN_CYRILLIC,
        "sentences": count_sentences(cited.text),
        "citations": len(cited.citations),
        "hit": any(supports(target, s) for s in cited.sources),
        "retrieved_hit": any(supports(target, s) for s in found),
    }


def violations(checks: dict) -> dict[str, bool]:
    return {
        "no_search": checks["searches"] == 0,
        "not_russian": not checks["russian"],
        "no_chunks": not checks["found"] and not checks["refused"],
        "refused_found": checks["retrieved_hit"] and checks["refused"],
        "unsupported": bool(checks["unsupported_citations"]),
    }


async def ask(
    agent: CompiledStateGraph, question: str, thread_id: str
) -> tuple[CitedAnswer, list[ToolMessage]]:
    """Answer as `/chat` does: the last message of the turn, cited against the thread.

    On the step limit the answer is the text `/chat` shows the user.
    """
    config = {"configurable": {"thread_id": thread_id}}
    try:
        result = await agent.ainvoke({"messages": [("user", question)]}, config)
        messages = result["messages"]
        answer = current_turn(messages)[-1].text
    except GraphRecursionError:
        messages = (await agent.aget_state(config)).values["messages"]
        answer = STEP_LIMIT_EXCEEDED
    searches = [
        m
        for m in current_turn(messages)
        if isinstance(m, ToolMessage) and m.name == "search_docs"
    ]
    return cite(messages, answer), searches


async def evaluate_one(
    agent: CompiledStateGraph,
    judge: Runnable[str, Evaluation],
    record: dict,
    thread_id: str,
) -> dict:
    """Ask and judge one question; an error goes to the `error` column.

    The row keeps whatever finished before the error: the answer and checks
    survive a failed judge call.
    """
    row = {"id": record["id"], "question": record["question"], "kind": record["kind"]}
    try:
        cited, searches = await ask(agent, record["question"], thread_id)
        row |= {"answer": cited.text, "sources": [s.label for s in cited.sources]}
        checks = check_answer(record, cited, searches)
        row |= checks | violations(checks)
        evaluation = evaluate_answer(judge, record["question"], cited.text)
        row |= {
            "relevance": evaluation.relevance,
            "explanation": evaluation.explanation,
        }
        row["error"] = ""
    except Exception as error:
        row["error"] = f"{type(error).__name__}: {error}"
    return row


async def evaluate(
    settings: Settings,
    model_name: str,
    judge: Runnable[str, Evaluation],
    questions: Sequence[dict],
    path: Path,
) -> list[dict]:
    """Ask the agent every question, each in its own thread, and judge the answers.

    Returns one row per question: the answer with citations, the judge's class
    and explanation, the code checks, the violations they show and the error,
    if any. Each row is written to the CSV at `path` as soon as it is ready.
    """
    model = get_chat_model(settings, settings.llm_provider, model_name)
    rows = []
    with csv_writer(path) as write:
        async with open_agent(model) as agent:
            for i, record in enumerate(questions):
                row = await evaluate_one(agent, judge, record, f"eval-{i}")
                write(row)
                rows.append(row)
    return rows


def pick(questions: list[dict], limit: int | None) -> list[dict]:
    """Return all questions, or a sample of `limit` that is the same on every run."""
    if limit is None or limit >= len(questions):
        return questions
    return random.Random(SEED).sample(questions, limit)


def csv_path(model_name: str) -> Path:
    return OUTPUT_DIR / f"rag-eval-{model_name.replace(':', '-').replace('/', '-')}.csv"


@contextmanager
def csv_writer(path: Path) -> Iterator[Callable[[dict], None]]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS, restval="")
        writer.writeheader()

        def write(row: dict) -> None:
            lists = {c: "; ".join(row[c]) for c in LIST_COLUMNS if c in row}
            writer.writerow(row | lists)
            file.flush()

        yield write


def main() -> None:
    """Ask the agent the docs questions, judge the answers and run the code checks.

    The judge is the monitoring one (`JUDGE_PROVIDER`, `JUDGE_MODEL`). Rows go to
    a CSV in `data/eval/` named after the agent's model.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="число вопросов в выборке")
    args = parser.parse_args()

    settings = get_settings()
    judge = build_judge(settings, get_judge_settings())
    questions = pick(load_questions(QUESTIONS), args.limit)

    model_name = settings.llm_model
    path = csv_path(model_name)
    rows = asyncio.run(evaluate(settings, model_name, judge.runnable, questions, path))
    failed = [row["id"] for row in rows if row["error"]]
    if failed:
        print(f"Ошибки в {len(failed)} из {len(rows)} вопросов: {', '.join(failed)}")


if __name__ == "__main__":
    main()
