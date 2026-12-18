from app.monitoring.config import JudgeSettings
from app.monitoring.judge_model import build_judge


def test_build_judge_names_its_model(make_settings):
    judge = build_judge(
        make_settings(),
        JudgeSettings(_env_file=None, provider="ollama", model="judge-model"),
    )
    assert judge.model_name == "ollama:judge-model"
    assert judge.runnable.config == {"run_name": "judge"}
