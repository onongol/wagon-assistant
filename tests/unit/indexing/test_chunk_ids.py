import pytest
from langchain_core.documents import Document

from app.indexing.chunk_ids import (
    CITATION_LENGTH,
    STORED_ID,
    chunk_id,
    chunk_key,
)


def test_key_is_a_stored_id():
    assert STORED_ID.fullmatch(chunk_key("ПР НК В.1", "текст"))


def test_key_is_stable():
    assert chunk_key("ПР НК В.1", "текст") == chunk_key("ПР НК В.1", "текст")


def test_same_text_in_other_document_gets_other_key():
    assert chunk_key("ПР НК В.1", "текст") != chunk_key("ЦВ-944", "текст")


def test_key_is_unambiguous_between_text_and_repeat_number():
    assert chunk_key("ПР НК В.1", "X\n1") != chunk_key("ПР НК В.1", "X", 1)


def test_chunk_id_is_the_start_of_the_stored_id():
    first = Document(id=chunk_key("ПР НК В.1", "первый"), page_content="первый")
    second = Document(id=chunk_key("ПР НК В.1", "второй"), page_content="второй")
    assert chunk_id(first) == first.id[:CITATION_LENGTH]
    assert chunk_id(first) != chunk_id(second)


def test_chunk_without_id_has_no_citation_number():
    with pytest.raises(ValueError, match="no id"):
        chunk_id(Document(page_content="текст"))


@pytest.mark.parametrize("stored_id", ["ЦВ-944:7", "3f9a0c", "3F9A0C" + "0" * 26])
def test_chunk_id_rejects_ids_that_are_not_content_hashes(stored_id):
    with pytest.raises(ValueError, match="make ingest"):
        chunk_id(Document(id=stored_id, page_content="текст"))
