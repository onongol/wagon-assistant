import pytest
from langchain_core.documents import Document

from app.ingest.db_save import save_chunks
from app.search.vector import search_by_vector

pytestmark = pytest.mark.integration

VECTORS = {"far": [0.0, 1.0], "near": [1.0, 0.0], "middle": [1.0, 1.0]}
QUERY = [1.0, 0.0]
INDEX_ROWS = 5000


@pytest.fixture
def table(settings, new_table):
    table = new_table()
    chunks = [make_chunk(chunk_id) for chunk_id in VECTORS]
    save_chunks(settings, table, chunks, list(VECTORS.values()))
    return table


def make_chunk(chunk_id, source="ПР НК В.1"):
    return Document(
        id=chunk_id,
        page_content=f"текст {chunk_id}",
        metadata={
            "source": source,
            "section": "Раздел 2 / Осмотр",
            "page": 3,
            "page_end": 4,
            "position": 0,
            "clauses": [],
        },
    )


def ids(chunks):
    return [chunk.id for chunk in chunks]


@pytest.mark.parametrize("limit", [1, 2, 3])
def test_nearest_chunks_come_first_up_to_the_limit(settings, table, limit):
    found = search_by_vector(settings, table, QUERY, limit=limit)
    assert ids(found) == ["near", "middle", "far"][:limit]


@pytest.mark.parametrize(
    ("query", "expected"),
    [(QUERY, ["near", "middle"]), ([-1.0, -1.0], [])],
    ids=["some", "none"],
)
def test_chunks_beyond_max_distance_are_left_out(settings, table, query, expected):
    assert ids(search_by_vector(settings, table, query, max_distance=0.6)) == expected


def test_found_chunk_keeps_text_and_citation_fields(settings, table):
    [chunk] = search_by_vector(settings, table, VECTORS["middle"], limit=1)
    assert chunk.id == "middle"
    assert chunk.page_content == "текст middle"
    assert chunk.metadata == {
        "source": "ПР НК В.1",
        "section": "Раздел 2 / Осмотр",
        "page": 3,
        "page_end": 4,
        "distance": pytest.approx(0, abs=1e-6),
    }


def test_only_the_requested_model_is_searched(settings, table, new_table):
    other = new_table()
    save_chunks(settings, other, [make_chunk("other")], [QUERY])
    assert ids(search_by_vector(settings, other, QUERY)) == ["other"]
    assert "other" not in ids(search_by_vector(settings, table, QUERY))


@pytest.mark.parametrize("source", ["Инструкция № 808", "инструкция", "808"])
def test_source_keeps_only_documents_whose_name_contains_it(
    settings, new_table, source
):
    table = new_table()
    chunks = [make_chunk("pr"), make_chunk("i808", "Инструкция № 808-2022 ПКБ ЦВ")]
    save_chunks(settings, table, chunks, [QUERY, [1.0, 0.5]])
    assert ids(search_by_vector(settings, table, QUERY, source=source)) == ["i808"]


def test_unknown_source_finds_nothing(settings, table):
    assert search_by_vector(settings, table, QUERY, source="ГОСТ") == []


def test_source_finds_far_chunks_past_the_index_candidates(settings, new_table):
    table = new_table()
    near = [make_chunk(f"near-{i}") for i in range(INDEX_ROWS)]
    far = [make_chunk(f"far-{i}", "Инструкция № 808") for i in range(3)]
    vectors = [[1.0, i / INDEX_ROWS] for i in range(INDEX_ROWS)] + [[0.0, 1.0]] * 3
    save_chunks(settings, table, near + far, vectors)
    found = search_by_vector(settings, table, QUERY, source="808")
    assert sorted(ids(found)) == ["far-0", "far-1", "far-2"]
