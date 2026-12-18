import argparse
import asyncio

from app.config import get_settings
from app.evaluation.questions import QUESTIONS, load_questions, pick
from app.evaluation.rag.report import csv_path
from app.evaluation.rag.runner import evaluate
from app.llm import get_chat_model
from app.monitoring.config import get_judge_settings
from app.monitoring.judge_model import build_judge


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
