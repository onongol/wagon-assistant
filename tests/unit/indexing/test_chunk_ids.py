import pytest
from langchain_core.documents import Document

from app.indexing.chunk_ids import (
    CITATION_LENGTH,
    STORED_ID,
    citation_id,
    make_chunk_id,
)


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
