from functools import cache
from uuid import UUID

import httpx
import psycopg
from celery.signals import worker_init
from pydantic import ValidationError

from app.config import get_settings
from app.db.config import DatabaseSettings, get_database_settings
from app.monitoring.config import get_judge_settings
from app.monitoring.db.load import load_answer
from app.monitoring.db.save import save_relevance
from app.monitoring.judge import evaluate_answer
from app.monitoring.judge_model import Judge, build_judge
from app.tracing.config import get_langfuse_settings
from app.tracing.judge_trace import JudgeTracer
from app.worker.celery_app import celery_app
from app.worker.enqueue import JUDGE_TASK

RETRY_ON = (
    ConnectionError,
    httpx.ConnectError,
    httpx.TimeoutException,
    psycopg.OperationalError,
)


@cache
def _db_settings() -> DatabaseSettings:
    return get_database_settings()


@cache
def _judge() -> Judge:
    return build_judge(get_settings(), get_judge_settings())


@worker_init.connect
def _check_judge(**_: object) -> None:
    try:
        _judge()
    except ValidationError as error:
        raise SystemExit(f"Judge settings are invalid: {error}") from error


@cache
def _tracer() -> JudgeTracer:
    return JudgeTracer.from_settings(get_langfuse_settings())


@celery_app.task(
    name=JUDGE_TASK,
    autoretry_for=RETRY_ON,
    retry_backoff=60,
    retry_backoff_max=600,
    retry_jitter=True,
    max_retries=8,
    soft_time_limit=300,
    time_limit=330,
)
def judge_answer(answer_id: str) -> None:
    answer_uuid = UUID(answer_id)
    stored = load_answer(_db_settings(), answer_uuid)
    if stored.relevance is not None:
        return

    judge = _judge()
    tracer = _tracer()
    try:
        evaluation = evaluate_answer(
            judge.runnable,
            stored.question,
            stored.answer,
            tracer.config(answer_id, stored.thread_id),
        )
        save_relevance(
            _db_settings(),
            answer_uuid,
            evaluation.relevance,
            evaluation.explanation,
            judge.model_name,
        )
        tracer.score(
            stored.trace_id,
            answer_id,
            evaluation.relevance,
            evaluation.explanation,
            judge.model_name,
        )
    finally:
        tracer.flush()
