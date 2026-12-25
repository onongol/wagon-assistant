from functools import partial

from app.db.config import DatabaseSettings
from app.evaluation.questions import QUESTIONS, load_questions
from app.evaluation.search.metrics import LIMIT, score_groups
from app.evaluation.search.ranking import ranks_by_kind
from app.llm.config import Settings
from app.search.docs import search_documentation


def evaluate_search(
    settings: Settings, db_settings: DatabaseSettings
) -> dict[str, dict[str, float]]:
    """Run every question through hybrid search and score the ranks by kind.

    Only search is measured, through the same `search_documentation` as `search_docs`.
    A chunk counts as found if its pages overlap the reference pages.
    """
    search = partial(search_documentation, settings, db_settings, limit=LIMIT)
    return score_groups(ranks_by_kind(load_questions(QUESTIONS), search))
