from functools import partial

from app.config import get_settings
from app.db.config import get_database_settings
from app.evaluation.output import output_path
from app.evaluation.questions import QUESTIONS, load_questions
from app.evaluation.search.metrics import LIMIT, score_groups
from app.evaluation.search.ranking import ranks_by_kind
from app.evaluation.search.report import write_table
from app.search.docs import search_documentation


def main() -> None:
    """Run every question through hybrid search and write hit@k and MRR to a CSV.

    Only search is measured, through the same `search_documentation` as `search_docs`.
    A chunk counts as found if its pages overlap the reference pages.
    """
    settings = get_settings()
    search = partial(
        search_documentation, settings, get_database_settings(), limit=LIMIT
    )
    ranks = ranks_by_kind(load_questions(QUESTIONS), search)

    path = output_path("search-eval", settings.embedding_model)
    write_table(path, "kind", score_groups(ranks))
    print(f"Метрики поиска записаны в {path}")


if __name__ == "__main__":
    main()
