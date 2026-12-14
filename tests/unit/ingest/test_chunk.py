from types import SimpleNamespace

import pytest
from docling_core.types.doc import DoclingDocument

from app.ingest import chunk as chunk_module
from app.ingest.chunk import chunk_document, chunk_key


def make_chunk(text, pages, headings=None):
    items = [
        SimpleNamespace(self_ref=f"#/{page}", prov=[SimpleNamespace(page_no=page)])
        for page in pages
    ]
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
        return chunk_document(DoclingDocument(name="test"), source="ПР НК В.1")

    return run


@pytest.mark.parametrize(
    ("pages", "first", "last"), [([4, 3, 5], 3, 5), ([7], 7, 7), ([7, 8], 7, 8)]
)
def test_page_range_covers_all_items(split, pages, first, last):
    [doc] = split(make_chunk("текст", pages))
    assert doc.metadata["source"] == "ПР НК В.1"
    assert (doc.metadata["page"], doc.metadata["page_end"]) == (first, last)


def test_chunks_without_pages_are_skipped_and_positions_stay_sequential(split):
    docs = split(
        make_chunk("первый", [1]),
        make_chunk("без страницы", []),
        make_chunk("два", [2]),
    )
    assert [doc.metadata["position"] for doc in docs] == [0, 1]
    assert [doc.page_content for doc in docs] == ["первый", "два"]


def test_headings_go_to_section_and_text(split):
    [doc] = split(make_chunk("текст", [1], ["Раздел 2", "Осмотр"]))
    assert doc.metadata["section"] == "Раздел 2 / Осмотр"
    assert doc.page_content == "Раздел 2\nОсмотр\nтекст"


def test_section_is_empty_without_headings(split):
    [doc] = split(make_chunk("текст", [1]))
    assert doc.metadata["section"] == ""


def test_clauses_continue_from_the_previous_kept_chunk(split):
    docs = split(
        make_chunk("3.2.1 Запрещается выпускать:", [34], ["3.2"]),
        make_chunk("без страницы", [], ["3.2"]),
        make_chunk("- износ гребня", [35], ["3.2"]),
    )
    assert [doc.metadata["clauses"] for doc in docs] == [["3.2.1"], ["3.2.1"]]


def test_table_of_contents_is_skipped_and_positions_stay_sequential(split):
    docs = split(
        make_chunk("титул", [1]),
        make_chunk("1 Область применения ... 4", [2], [" СОДЕРЖАНИЕ "]),
        make_chunk("текст", [3], ["1 Область применения"]),
    )
    assert [doc.metadata["position"] for doc in docs] == [0, 1]
    assert [doc.page_content for doc in docs] == [
        "титул",
        "1 Область применения\nтекст",
    ]


def test_id_is_the_key_of_source_and_text_with_headings(split):
    [doc] = split(make_chunk("текст", [1], ["Осмотр"]))
    assert doc.id == chunk_key("ПР НК В.1", "Осмотр\nтекст")
    assert len(doc.id) == 32
    assert int(doc.id, 16) >= 0


def test_id_does_not_depend_on_position(split):
    [alone] = split(make_chunk("текст", [2]))
    _, moved = split(make_chunk("новый", [1]), make_chunk("текст", [2]))
    assert moved.metadata["position"] != alone.metadata["position"]
    assert moved.id == alone.id


def test_same_text_in_other_document_gets_other_id():
    assert chunk_key("ПР НК В.1", "текст") != chunk_key("ЦВ-944", "текст")


def test_repeated_text_gets_its_repeat_number_and_first_keeps_plain_id(split):
    docs = split(
        make_chunk("строка бланка", [1]),
        make_chunk("другое", [2]),
        make_chunk("строка бланка", [3]),
        make_chunk("строка бланка", [4]),
    )
    assert [doc.id for doc in docs] == [
        chunk_key("ПР НК В.1", "строка бланка"),
        chunk_key("ПР НК В.1", "другое"),
        chunk_key("ПР НК В.1", "строка бланка", 1),
        chunk_key("ПР НК В.1", "строка бланка", 2),
    ]
    assert len(set(doc.id for doc in docs)) == 4


def test_key_is_unambiguous_between_text_and_repeat_number():
    assert chunk_key("ПР НК В.1", "X\n1") != chunk_key("ПР НК В.1", "X", 1)
