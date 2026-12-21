import pytest
from langchain_core.documents import Document

from app.search.rrf import RRF_K, merge_by_id, rrf, rrf_scores


def chunk(chunk_id, **metadata):
    return Document(id=chunk_id, page_content=f"текст {chunk_id}", metadata=metadata)


def ids(chunks):
    return [doc.id for doc in chunks]


def test_scores_follow_the_place_in_one_ranking():
    assert rrf_scores([chunk("a"), chunk("b")]) == {
        "a": pytest.approx(1 / (RRF_K + 1)),
        "b": pytest.approx(1 / (RRF_K + 2)),
    }


def test_scores_add_up_over_rankings():
    scores = rrf_scores([chunk("a"), chunk("both")], [chunk("both")])
    assert scores["both"] == pytest.approx(1 / (RRF_K + 2) + 1 / (RRF_K + 1))


def test_k_changes_the_scores():
    assert rrf_scores([chunk("a")], k=0) == {"a": pytest.approx(1.0)}


def test_no_rankings_give_no_scores():
    assert rrf_scores() == {}


def test_merge_keeps_one_chunk_per_id_with_all_metadata():
    by_vector = [chunk("a", source="ПР НК В.1", distance=0.2), chunk("b")]
    by_text = [chunk("a", source="ПР НК В.1", score=7.5)]
    merged = merge_by_id(by_vector, by_text)
    assert list(merged) == ["a", "b"]
    assert merged["a"].page_content == "текст a"
    assert merged["a"].metadata == {
        "source": "ПР НК В.1",
        "distance": 0.2,
        "score": 7.5,
    }


def test_merge_does_not_change_input_chunks():
    by_vector = [chunk("a", distance=0.2)]
    by_text = [chunk("a", score=7.5)]
    merged = merge_by_id(by_vector, by_text)
    merged["a"].metadata["extra"] = 1
    assert by_vector[0].metadata == {"distance": 0.2}
    assert by_text[0].metadata == {"score": 7.5}


def test_best_scored_chunk_comes_first_with_its_score():
    found = rrf([chunk("a"), chunk("both")], [chunk("both"), chunk("b")], limit=5)
    assert ids(found) == ["both", "a", "b"]
    assert found[0].metadata["rrf"] == pytest.approx(1 / (RRF_K + 2) + 1 / (RRF_K + 1))


def test_found_chunk_keeps_metadata_from_every_ranking():
    by_vector = [chunk("a", distance=0.2)]
    by_text = [chunk("a", score=7.5)]
    [found] = rrf(by_vector, by_text, limit=5)
    assert found.metadata == {
        "distance": 0.2,
        "score": 7.5,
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
