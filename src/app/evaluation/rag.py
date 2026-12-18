import argparse
import asyncio
import csv
import random
import re
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, get_args, get_type_hints

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, ToolMessage
from langchain_core.runnables import Runnable
from langgraph.graph.state import CompiledStateGraph

from app.agent import AgentResult, ask, open_agent
from app.config import get_settings
from app.evaluation.questions import QUESTIONS, Question, load_questions
from app.llm import get_chat_model
from app.monitoring.config import get_judge_settings
from app.monitoring.judge import Evaluation, evaluate_answer
from app.monitoring.judge_model import build_judge
from app.search.citations import UNSUPPORTED, CitedAnswer
from app.search.sources import Source, found_sources

REFUSAL = re.compile(
    r"не найден|не нашл|не знаю|нет (?:информации|данных|сведений)", re.IGNORECASE
)
SENTENCE_BREAK = re.compile(r"(?<=[.!?…])\s+|\n+")
BRACKETS = re.compile(r"\[[^\[\]]*\]")
MIN_CYRILLIC = 0.5
SEED = 42
OUTPUT_DIR = Path("data/eval")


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


@dataclass(frozen=True)
class Violations:
    no_search: bool
    not_russian: bool
    no_chunks: bool
    refused_found: bool
    unsupported: bool


@dataclass(frozen=True)
class Checks:
    unsupported_citations: list[str]
    searches: int
    found: bool
    refused: bool
    russian: bool
    sentences: int
    citations: int
    hit: bool
    retrieved_hit: bool

    def violations(self) -> Violations:
        return Violations(
            no_search=self.searches == 0,
            not_russian=not self.russian,
            no_chunks=not self.found and not self.refused,
            refused_found=self.retrieved_hit and self.refused,
            unsupported=bool(self.unsupported_citations),
        )


@dataclass
class Row:
    id: str
    question: str
    kind: str
    answer: str = ""
    sources: list[str] = field(default_factory=list)
    checks: Checks | None = None
    violations: Violations | None = None
    relevance: str = ""
    explanation: str = ""
    error: str = ""


def _nested_fields(cls: type) -> dict[str, type]:
    return {
        name: part
        for name, hint in get_type_hints(cls).items()
        for part in get_args(hint)
        if is_dataclass(part)
    }


NESTED = _nested_fields(Row)
COLUMNS = tuple(
    name
    for f in fields(Row)
    for name in (
        [g.name for g in fields(NESTED[f.name])] if f.name in NESTED else [f.name]
    )
)
VIOLATIONS = tuple(f.name for f in fields(Violations))


def flat(row: Row) -> dict[str, Any]:
    """Return the row as one level of columns; a missing check group is left out."""
    columns: dict[str, Any] = {}
    for f in fields(row):
        value = getattr(row, f.name)
        if f.name not in NESTED:
            columns[f.name] = value
        elif value is not None:
            columns |= {g.name: getattr(value, g.name) for g in fields(value)}
    return columns


def check_answer(
    question: Question, cited: CitedAnswer, searches: Sequence[BaseMessage]
) -> Checks:
    target = question.target
    found = found_sources(searches).values()
    return Checks(
        unsupported_citations=cited.unsupported,
        searches=len(searches),
        found=bool(found),
        refused=bool(REFUSAL.search(cited.text)),
        russian=cyrillic_share(cited.text) >= MIN_CYRILLIC,
        sentences=count_sentences(cited.text),
        citations=len(cited.citations),
        hit=any(supports(target, s) for s in cited.sources),
        retrieved_hit=any(supports(target, s) for s in found),
    )


def search_results(result: AgentResult) -> list[ToolMessage]:
    return [
        m
        for m in result.messages
        if isinstance(m, ToolMessage) and m.name == "search_docs"
    ]


async def evaluate_one(
    agent: CompiledStateGraph,
    judge: Runnable[str, Evaluation],
    question: Question,
    thread_id: str,
    time_limit: float,
) -> Row:
    """Ask and judge one question; an error goes to the `error` column.

    The row keeps whatever finished before the error: the answer and checks
    survive a failed judge call.
    """
    row = Row(id=question.id, question=question.question, kind=question.kind)
    try:
        result = await ask(
            agent,
            question.question,
            {"configurable": {"thread_id": thread_id}},
            time_limit=time_limit,
        )
        cited, searches = result.cited, search_results(result)
        row.answer, row.sources = cited.text, [s.label for s in cited.sources]
        row.checks = check_answer(question, cited, searches)
        row.violations = row.checks.violations()
        evaluation = evaluate_answer(judge, question.question, cited.text)
        row.relevance, row.explanation = evaluation.relevance, evaluation.explanation
    except Exception as error:
        row.error = f"{type(error).__name__}: {error}"
    return row


async def answer_questions(
    agent: CompiledStateGraph,
    judge: Runnable[str, Evaluation],
    questions: Sequence[Question],
    time_limit: float,
) -> AsyncIterator[dict[str, Any]]:
    """Ask and judge each question in its own thread; yield the rows one by one."""
    for i, question in enumerate(questions):
        row = await evaluate_one(agent, judge, question, f"eval-{i}", time_limit)
        yield flat(row)


async def evaluate(
    model: BaseChatModel,
    judge: Runnable[str, Evaluation],
    questions: Sequence[Question],
    path: Path,
    time_limit: float,
) -> list[dict[str, Any]]:
    """Ask the agent on `model` every question and judge the answers.

    Returns one row per question: the answer with citations, the judge's class
    and explanation, the code checks, the violations they show and the error,
    if any. Each row is written to the CSV at `path` as soon as it is ready.
    """
    rows = []
    with csv_writer(path) as write:
        async with open_agent(model) as agent:
            async for row in answer_questions(agent, judge, questions, time_limit):
                write(row)
                rows.append(row)
    return rows


def pick(questions: list[Question], limit: int | None) -> list[Question]:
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
            lists = {k: "; ".join(v) for k, v in row.items() if isinstance(v, list)}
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
    model = get_chat_model(settings, settings.llm_provider, model_name)
    path = csv_path(model_name)
    rows = asyncio.run(
        evaluate(model, judge.runnable, questions, path, settings.agent_timeout)
    )
    failed = [row["id"] for row in rows if row["error"]]
    if failed:
        print(f"Ошибки в {len(failed)} из {len(rows)} вопросов: {', '.join(failed)}")


if __name__ == "__main__":
    main()
