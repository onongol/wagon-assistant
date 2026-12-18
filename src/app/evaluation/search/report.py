import csv
from pathlib import Path


def write_table(path: Path, title: str, rows: dict[str, dict[str, float]]) -> None:
    """Write one row per group; the columns are the keys `score` returns."""
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [title, *next(iter(rows.values()))]
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows({title: name, **row} for name, row in rows.items())
