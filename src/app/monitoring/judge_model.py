from dataclasses import dataclass

from langchain_core.runnables import Runnable

from app.llm.config import model_name
from app.llm.models import build_chat_model
from app.monitoring.config import JudgeSettings
from app.monitoring.judge import Evaluation, get_judge


@dataclass(frozen=True)
class Judge:
    runnable: Runnable[str, Evaluation]
    model_name: str


def build_judge(settings: JudgeSettings) -> Judge:
    model = build_chat_model(
        provider=settings.judge_provider,
        model=settings.judge_model,
        timeout=settings.judge_timeout,
        google_api_key=settings.judge_google_api_key,
        ollama_base_url=settings.judge_ollama_base_url,
        ollama_num_ctx=settings.judge_ollama_num_ctx,
        ollama_thinking=settings.judge_ollama_thinking,
    )
    return Judge(
        get_judge(model), model_name(settings.judge_provider, settings.judge_model)
    )
