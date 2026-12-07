import pytest
from langchain_core.documents import Document

from app.search.rrf import RRF_K, rrf


def chunk(chunk_id, **metadata):
    return Document(id=chunk_id, page_content=f"текст {chunk_id}", metadata=metadata)


def ids(chunks):
    return [doc.id for doc in chunks]


def test_single_ranking_keeps_its_order_and_scores_by_place():
    found = rrf([chunk("a"), chunk("b")], limit=5)
    assert ids(found) == ["a", "b"]
    assert [doc.metadata["rrf"] for doc in found] == [
        pytest.approx(1 / (RRF_K + 1)),
        pytest.approx(1 / (RRF_K + 2)),
    ]


def test_chunk_found_by_both_rankings_rises_to_the_top():
    found = rrf([chunk("a"), chunk("both")], [chunk("both"), chunk("b")], limit=5)
    assert ids(found) == ["both", "a", "b"]
    assert found[0].metadata["rrf"] == pytest.approx(1 / (RRF_K + 2) + 1 / (RRF_K + 1))


def test_chunk_keeps_text_and_metadata_from_every_ranking():
    by_vector = [chunk("a", source="ПР НК В.1", distance=0.2)]
    by_text = [chunk("a", source="ПР НК В.1", score=7.5, match=1.0)]
    [found] = rrf(by_vector, by_text, limit=5)
    assert found.page_content == "текст a"
    assert found.metadata == {
        "source": "ПР НК В.1",
        "distance": 0.2,
        "score": 7.5,
        "match": 1.0,
        "rrf": pytest.approx(2 / (RRF_K + 1)),
    }


def test_input_chunks_are_not_changed():
    by_vector = [chunk("a", distance=0.2)]
    rrf(by_vector, [chunk("a", score=7.5)], limit=5)
    assert by_vector[0].metadata == {"distance": 0.2}


def test_limit_cuts_the_list():
    found = rrf([chunk("a"), chunk("b"), chunk("c")], [chunk("d")], limit=2)
    assert ids(found) == ["a", "d"]


@pytest.mark.parametrize("rankings", [[], [[], []]], ids=["no-rankings", "empty"])
def test_nothing_to_merge_gives_an_empty_list(rankings):
    assert rrf(*rankings, limit=5) == []
