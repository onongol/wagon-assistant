import argparse
import asyncio

from app.evaluation.questions import (
    NO_ANSWER,
    QUESTIONS,
    load_no_answer_questions,
    load_questions,
    pick,
)
from app.evaluation.rag.report import csv_path
from app.evaluation.rag.runner import evaluate
from app.llm.config import get_settings
from app.llm.models import get_chat_model
from app.monitoring.config import get_judge_settings
from app.monitoring.judge_model import build_judge


def main() -> None:
    """Evaluate the agent's answers to the docs questions into a CSV in `data/eval/`.

    `--limit` does not apply to the questions the docs do not answer.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="число вопросов с ответом в выборке")
    args = parser.parse_args()

    settings = get_settings()
    judge = build_judge(get_judge_settings())
    no_answer = [q for q in load_no_answer_questions(QUESTIONS) if q.kind == NO_ANSWER]
    questions = [*no_answer, *pick(load_questions(QUESTIONS), args.limit)]

    model_name = settings.llm_model
    model = get_chat_model(settings, settings.llm_provider, model_name)
    path = csv_path(model_name)

    asyncio.run(
        evaluate(model, judge.runnable, questions, path, settings.agent_timeout)
    )


if __name__ == "__main__":
    main()
