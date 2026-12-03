from types import SimpleNamespace

import pytest

from app.ingest import chunk as chunk_module
from app.ingest.chunk import chunk_document


def make_chunk(text, pages, headings=None):
    items = [SimpleNamespace(prov=[SimpleNamespace(page_no=page)]) for page in pages]
    return SimpleNamespace(
        text=text, meta=SimpleNamespace(doc_items=items, headings=headings)
    )


class FakeChunker:
    def __init__(self, chunks):
        self.chunks = chunks

    def chunk(self, doc):
        return self.chunks

    def contextualize(self, chunk):
        return "\n".join([*(chunk.meta.headings or []), chunk.text])


@pytest.fixture
def split(monkeypatch):
    def run(*chunks):
        monkeypatch.setattr(chunk_module, "_chunker", lambda: FakeChunker(chunks))
        return chunk_document(doc=None, source="ПР НК В.1")

    return run


@pytest.mark.parametrize(
    ("pages", "first", "last"), [([4, 3, 5], 3, 5), ([7], 7, 7), ([7, 8], 7, 8)]
)
def test_page_range_covers_all_items(split, pages, first, last):
    [doc] = split(make_chunk("текст", pages))
    assert doc.metadata["source"] == "ПР НК В.1"
    assert (doc.metadata["page"], doc.metadata["page_end"]) == (first, last)


def test_chunks_without_pages_are_skipped_and_ids_stay_sequential(split):
    docs = split(
        make_chunk("первый", [1]),
        make_chunk("без страницы", []),
        make_chunk("два", [2]),
    )
    assert [doc.id for doc in docs] == ["ПР НК В.1:0", "ПР НК В.1:1"]
    assert [doc.page_content for doc in docs] == ["первый", "два"]


def test_headings_go_to_section_and_text(split):
    [doc] = split(make_chunk("текст", [1], ["Раздел 2", "Осмотр"]))
    assert doc.metadata["section"] == "Раздел 2 / Осмотр"
    assert doc.page_content == "Раздел 2\nОсмотр\nтекст"


def test_section_is_empty_without_headings(split):
    [doc] = split(make_chunk("текст", [1]))
    assert doc.metadata["section"] == ""
