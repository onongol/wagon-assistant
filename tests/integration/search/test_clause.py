import uuid

import pytest
from langchain_core.documents import Document
from psycopg import sql

from app.db.connect import connect, table_name
from app.ingest.db_save import save_chunk
from app.search.clause import search_by_clause

pytestmark = pytest.mark.integration

PR_NK = "ПР НК В.1"
I808 = "Инструкция № 808-2022 ПКБ ЦВ"
CHUNKS = [
    (PR_NK, 100, 35, ["3.2.1", "3.2.2"]),
    (PR_NK, 99, 34, ["3.2.1"]),
    (PR_NK, 98, 34, ["3.1"]),
    (PR_NK, 40, 29, ["4.5"]),
    (PR_NK, 9, 16, ["4.4", "4.5"]),
    (I808, 50, 20, ["4.5"]),
]


@pytest.fixture
def new_model(settings):
    names = []

    def create():
        names.append(f"test-{uuid.uuid4().hex}")
        return names[-1]

    yield create
    with connect(settings) as conn:
        for name in names:
            conn.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(table_name(name)))


@pytest.fixture
def model(settings, new_model):
    name = new_model()
    chunks = [make_chunk(*chunk) for chunk in CHUNKS]
    save_chunk(settings, name, chunks, [[1.0, 0.0]] * len(chunks))
    return name


def make_chunk(source, position, page, clauses):
    return Document(
        id=f"{source}:{position}",
        page_content=f"текст {position}",
        metadata={
            "source": source,
            "position": position,
            "section": "Раздел 3",
            "page": page,
            "page_end": page,
            "clauses": clauses,
        },
    )


def ids(chunks):
    return [chunk.id for chunk in chunks]


def test_clause_over_several_chunks_comes_in_document_order(settings, model):
    found = search_by_clause(settings, model, "3.2.1")
    assert ids(found) == [f"{PR_NK}:99", f"{PR_NK}:100"]


def test_same_number_in_several_places_comes_by_source_then_position(settings, model):
    found = search_by_clause(settings, model, "4.5")
    assert ids(found) == [f"{I808}:50", f"{PR_NK}:9", f"{PR_NK}:40"]


@pytest.mark.parametrize("clause", ["4", "3.2", "9.9.9", ""])
def test_only_the_exact_number_matches(settings, model, clause):
    assert search_by_clause(settings, model, clause) == []


def test_limit_applies_to_each_document(settings, model):
    assert ids(search_by_clause(settings, model, "4.5", limit=1)) == [
        f"{I808}:50",
        f"{PR_NK}:9",
    ]


def test_found_chunk_keeps_text_and_citation_fields(settings, model):
    [chunk] = search_by_clause(settings, model, "3.1")
    assert chunk.id == f"{PR_NK}:98"
    assert chunk.page_content == "текст 98"
    assert chunk.metadata == {
        "source": PR_NK,
        "section": "Раздел 3",
        "page": 34,
        "page_end": 34,
    }


def test_only_the_requested_model_is_searched(settings, model, new_model):
    other = new_model()
    save_chunk(settings, other, [make_chunk(PR_NK, 1, 2, ["3.1"])], [[1.0, 0.0]])
    assert ids(search_by_clause(settings, other, "3.1")) == [f"{PR_NK}:1"]
    assert f"{PR_NK}:1" not in ids(search_by_clause(settings, model, "3.1"))


@pytest.mark.parametrize("source", ["ПР НК", "пр нк", "В.1"])
def test_source_keeps_only_documents_whose_name_contains_it(settings, model, source):
    found = search_by_clause(settings, model, "4.5", source=source)
    assert ids(found) == [f"{PR_NK}:9", f"{PR_NK}:40"]


def test_unknown_source_finds_nothing(settings, model):
    assert search_by_clause(settings, model, "4.5", source="ГОСТ") == []


def test_limit_counts_only_chunks_of_the_source(settings, model):
    found = search_by_clause(settings, model, "4.5", limit=1, source="808")
    assert ids(found) == [f"{I808}:50"]
