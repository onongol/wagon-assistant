from app.monitoring.config import JudgeSettings
from app.monitoring.judge_model import build_judge


def test_build_judge_names_its_model():
    judge = build_judge(JudgeSettings(_env_file=None, judge_model="judge-model"))
    assert judge.model_name == "ollama:judge-model"
    assert judge.runnable.config == {"run_name": "judge"}
