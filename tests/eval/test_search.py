import csv
from pathlib import Path

import pytest

from app.db.config import get_database_settings
from app.evaluation.output import output_path
from app.evaluation.search.metrics import TOTAL
from app.evaluation.search.runner import evaluate_search
from app.llm.config import get_settings
from app.search.docs import DOCS_LIMIT

pytestmark = pytest.mark.eval

BASELINE_DIR = Path("eval/baseline")
ALLOWED_SHARE = 0.95
HIT = f"hit@{DOCS_LIMIT}"


def baseline_hit(embedding_model: str) -> float:
    path = BASELINE_DIR / output_path("search-eval", embedding_model).name
    with path.open(encoding="utf-8", newline="") as file:
        rows = {row["kind"]: row for row in csv.DictReader(file)}
    return float(rows[TOTAL][HIT])


def test_hybrid_search_keeps_its_hit_rate():
    settings = get_settings()
    baseline = baseline_hit(settings.embedding_model)

    scores = evaluate_search(settings, get_database_settings())

    by_kind = ", ".join(f"{kind} {row[HIT]:.2f}" for kind, row in scores.items())
    assert scores[TOTAL][HIT] >= baseline * ALLOWED_SHARE, (
        f"{settings.embedding_model}, {HIT}: {by_kind}; baseline {baseline:.2f}"
    )
