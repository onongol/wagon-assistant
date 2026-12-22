import pytest
from langchain_core.documents import Document

from app.indexing.chunk_ids import (
    CITATION_LENGTH,
    STORED_ID,
    chunks_hash,
    citation_id,
    make_chunk_id,
)


def _chunk(text: str, **metadata) -> Document:
    return Document(
        id=make_chunk_id("ПР НК В.1", text),
        page_content=text,
        metadata={"page": 1, "position": 0, **metadata},
    )


def test_chunks_hash_is_stable():
    chunks = [_chunk("первый"), _chunk("второй", position=1)]
    assert chunks_hash(chunks) == chunks_hash(list(chunks))


def test_chunks_hash_ignores_metadata_key_order():
    first = Document(
        id=make_chunk_id("ПР НК В.1", "т"), page_content="т", metadata={"a": 1, "b": 2}
    )
    second = Document(id=first.id, page_content="т", metadata={"b": 2, "a": 1})
    assert chunks_hash([first]) == chunks_hash([second])


def test_chunks_hash_changes_with_order():
    first, second = _chunk("первый"), _chunk("второй")
    assert chunks_hash([first, second]) != chunks_hash([second, first])


def test_chunks_hash_changes_with_text():
    assert chunks_hash([_chunk("первый")]) != chunks_hash([_chunk("другой")])


def test_chunks_hash_changes_when_only_the_page_moves():
    assert chunks_hash([_chunk("первый")]) != chunks_hash([_chunk("первый", page=2)])


def test_chunks_hash_requires_ids():
    with pytest.raises(ValueError, match="no id"):
        chunks_hash([Document(page_content="текст")])


def test_chunk_id_is_a_stored_id():
    assert STORED_ID.fullmatch(make_chunk_id("ПР НК В.1", "текст"))


def test_chunk_id_is_stable():
    assert make_chunk_id("ПР НК В.1", "текст") == make_chunk_id("ПР НК В.1", "текст")


def test_same_text_in_other_document_gets_other_chunk_id():
    assert make_chunk_id("ПР НК В.1", "текст") != make_chunk_id("ЦВ-944", "текст")


def test_chunk_id_is_unambiguous_between_text_and_repeat_number():
    assert make_chunk_id("ПР НК В.1", "X\n1") != make_chunk_id("ПР НК В.1", "X", 1)


def test_citation_id_is_the_start_of_the_stored_id():
    first = Document(id=make_chunk_id("ПР НК В.1", "первый"), page_content="первый")
    second = Document(id=make_chunk_id("ПР НК В.1", "второй"), page_content="второй")
    assert citation_id(first) == first.id[:CITATION_LENGTH]
    assert citation_id(first) != citation_id(second)


def test_chunk_without_id_has_no_citation_number():
    with pytest.raises(ValueError, match="no id"):
        citation_id(Document(page_content="текст"))


@pytest.mark.parametrize("stored_id", ["ЦВ-944:7", "3f9a0c", "3F9A0C" + "0" * 26])
def test_citation_id_rejects_ids_that_are_not_content_hashes(stored_id):
    with pytest.raises(ValueError, match="make ingest"):
        citation_id(Document(id=stored_id, page_content="текст"))
