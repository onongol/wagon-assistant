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
    assert [doc.metadata["position"] for doc in docs] == [0, 1]
    assert [doc.page_content for doc in docs] == ["первый", "два"]


def test_headings_go_to_section_and_text(split):
    [doc] = split(make_chunk("текст", [1], ["Раздел 2", "Осмотр"]))
    assert doc.metadata["section"] == "Раздел 2 / Осмотр"
    assert doc.page_content == "Раздел 2\nОсмотр\nтекст"


def test_section_is_empty_without_headings(split):
    [doc] = split(make_chunk("текст", [1]))
    assert doc.metadata["section"] == ""


def test_clause_numbers_at_line_start_go_to_clauses(split):
    text = (
        "2.8.2 На станциях перед спусками.\n"
        "- 2.8.3. Время от начала отпуска.\n"
        "01.01.2013г. введено, см. п. 4.5 выше."
    )
    [doc] = split(make_chunk(text, [1], ["2.8 Спуски"]))
    assert doc.metadata["clauses"] == ["2.8.2", "2.8.3"]


def test_chunk_continues_last_clause_of_previous_chunk_in_same_section(split):
    docs = split(
        make_chunk("3.2.1 Запрещается выпускать:\n- трещина", [34], ["3.2"]),
        make_chunk("- износ гребня", [35], ["3.2"]),
        make_chunk("- прокат\n3.2.2 На участках", [36], ["3.2"]),
        make_chunk("3.2.3 Требования к колесам", [37], ["3.2"]),
        make_chunk("Осмотр производится", [38], ["3.3"]),
    )
    assert [doc.metadata["clauses"] for doc in docs] == [
        ["3.2.1"],
        ["3.2.1"],
        ["3.2.1", "3.2.2"],
        ["3.2.3"],
        [],
    ]


def test_table_of_contents_is_skipped_and_ids_stay_sequential(split):
    docs = split(
        make_chunk("титул", [1]),
        make_chunk("1 Область применения ... 4", [2], [" СОДЕРЖАНИЕ "]),
        make_chunk("текст", [3], ["1 Область применения"]),
    )
    assert [doc.id for doc in docs] == ["ПР НК В.1:0", "ПР НК В.1:1"]
    assert [doc.page_content for doc in docs] == [
        "титул",
        "1 Область применения\nтекст",
    ]
