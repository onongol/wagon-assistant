from app.db.config import get_database_settings
from app.evaluation.output import output_path
from app.evaluation.search.report import write_table
from app.evaluation.search.runner import evaluate_search
from app.llm.config import get_settings


def main() -> None:
    """Write hit@k and MRR of hybrid search to a CSV in `data/eval/`."""
    settings = get_settings()
    rows = evaluate_search(settings, get_database_settings())

    path = output_path("search-eval", settings.embedding_model)
    write_table(path, "kind", rows)
    print(f"Метрики поиска записаны в {path}")


if __name__ == "__main__":
    main()
