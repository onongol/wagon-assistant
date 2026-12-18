from pathlib import Path

OUTPUT_DIR = Path("data/eval")


def output_path(name: str, model_name: str) -> Path:
    return OUTPUT_DIR / f"{name}-{model_name.replace(':', '-').replace('/', '-')}.csv"
