from dataclasses import dataclass

from langchain_core.runnables import Runnable

from app.config import Settings, model_name
from app.llm import get_chat_model
from app.monitoring.config import JudgeSettings
from app.monitoring.judge import Evaluation, get_judge


@dataclass(frozen=True)
class Judge:
    runnable: Runnable[str, Evaluation]
    model_name: str


def build_judge(settings: Settings, judge: JudgeSettings) -> Judge:
    return Judge(
        get_judge(get_chat_model(settings, judge.provider, judge.model)),
        model_name(judge.provider, judge.model),
    )
