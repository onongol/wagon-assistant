import csv
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, get_args, get_type_hints

from app.evaluation.rag.checks import Checks, Violations

OUTPUT_DIR = Path("data/eval")


@dataclass
class Row:
    id: str
    question: str
    kind: str
    answer: str = ""
    sources: list[str] = field(default_factory=list)
    checks: Checks | None = None
    violations: Violations | None = None
    relevance: str = ""
    explanation: str = ""
    error: str = ""


def _nested_fields(cls: type) -> dict[str, type]:
    return {
        name: part
        for name, hint in get_type_hints(cls).items()
        for part in get_args(hint)
        if is_dataclass(part)
    }


NESTED = _nested_fields(Row)
COLUMNS = tuple(
    name
    for f in fields(Row)
    for name in (
        [g.name for g in fields(NESTED[f.name])] if f.name in NESTED else [f.name]
    )
)


def flat(row: Row) -> dict[str, Any]:
    """Return the row as one level of columns; a missing check group is left out."""
    columns: dict[str, Any] = {}
    for f in fields(row):
        value = getattr(row, f.name)
        if f.name not in NESTED:
            columns[f.name] = value
        elif value is not None:
            columns |= {g.name: getattr(value, g.name) for g in fields(value)}
    return columns


def csv_path(model_name: str) -> Path:
    return OUTPUT_DIR / f"rag-eval-{model_name.replace(':', '-').replace('/', '-')}.csv"


@contextmanager
def csv_writer(path: Path) -> Iterator[Callable[[dict], None]]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS, restval="")
        writer.writeheader()

        def write(row: dict) -> None:
            lists = {k: "; ".join(v) for k, v in row.items() if isinstance(v, list)}
            writer.writerow(row | lists)
            file.flush()

        yield write
