from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable
from langgraph.graph.state import CompiledStateGraph

from app.agent import AgentError, ask, open_agent
from app.evaluation.questions import NoAnswerQuestion, Question
from app.evaluation.rag.checks import check_answer, search_results
from app.evaluation.rag.report import Row, csv_writer, flat
from app.monitoring.judge import Evaluation, aevaluate_answer


async def evaluate_one(
    agent: CompiledStateGraph,
    judge: Runnable[str, Evaluation],
    question: Question | NoAnswerQuestion,
    thread_id: str,
    time_limit: float,
) -> Row:
    """Ask and check one question; judge it only if the docs have the answer.

    On an error the row keeps what was done before it.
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
        if not row.checks.answerable:
            return row
        evaluation = await aevaluate_answer(judge, question.question, cited.text)
        row.relevance, row.explanation = evaluation.relevance, evaluation.explanation
    except AgentError as error:
        cause = error.__cause__
        row.error = f"{type(error).__name__}: {type(cause).__name__}: {cause}"
    except Exception as error:
        row.error = f"{type(error).__name__}: {error}"

    return row


async def answer_questions(
    agent: CompiledStateGraph,
    judge: Runnable[str, Evaluation],
    questions: Sequence[Question | NoAnswerQuestion],
    time_limit: float,
) -> AsyncIterator[dict[str, Any]]:
    """Evaluate each question in its own thread; yield the rows one by one."""
    for i, question in enumerate(questions):
        row = await evaluate_one(agent, judge, question, f"eval-{i}", time_limit)
        yield flat(row)


async def evaluate(
    model: BaseChatModel,
    judge: Runnable[str, Evaluation],
    questions: Sequence[Question | NoAnswerQuestion],
    path: Path,
    time_limit: float,
) -> list[dict[str, Any]]:
    """Ask the agent on `model` every question and check the answers.

    Returns one row per question: the answer with citations, the code checks,
    the violations they show and the error, if any. The judge's class and
    explanation are filled only for questions the docs answer. Each row is
    written to the CSV at `path` as soon as it is ready.
    """
    rows = []
    with csv_writer(path) as write:
        async with open_agent(model) as agent:
            async for row in answer_questions(agent, judge, questions, time_limit):
                write(row)
                rows.append(row)
    return rows
