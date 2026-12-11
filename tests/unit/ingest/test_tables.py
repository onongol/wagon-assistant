from docling_core.transforms.chunker.hierarchical_chunker import DocChunk, DocMeta
from docling_core.types.doc import DocItemLabel, DoclingDocument, TableData

from app.ingest.tables import table_captions, with_caption

CAPTION = "Таблица П-2 - Периодичность ТО-3 и ДР"


def add_table(doc, caption=None):
    table = doc.add_table(data=TableData(num_rows=1, num_cols=1))
    if caption:
        text = doc.add_text(label=DocItemLabel.CAPTION, text=caption, parent=table)
        table.captions.append(text.get_ref())
    return table


def chunk(text, *items):
    return DocChunk(text=text, meta=DocMeta(doc_items=list(items), headings=None))


def test_table_keeps_its_own_caption():
    doc = DoclingDocument(name="test")
    table = add_table(doc, CAPTION)
    assert table_captions(doc) == {table.self_ref: CAPTION}


def test_table_right_after_a_table_continues_its_caption():
    doc = DoclingDocument(name="test")
    first = add_table(doc, CAPTION)
    second = add_table(doc)
    third = add_table(doc)
    assert table_captions(doc) == {
        first.self_ref: CAPTION,
        second.self_ref: CAPTION,
        third.self_ref: CAPTION,
    }


def test_next_table_with_its_own_caption_is_not_continued():
    doc = DoclingDocument(name="test")
    add_table(doc, CAPTION)
    second = add_table(doc, "Таблица П-3 - Сроки КР")
    assert table_captions(doc)[second.self_ref] == "Таблица П-3 - Сроки КР"


def test_anything_between_tables_breaks_the_caption():
    doc = DoclingDocument(name="test")
    add_table(doc, CAPTION)
    doc.add_heading("Продолжение таблицы П-2")
    after_heading = add_table(doc)
    doc.add_text(label=DocItemLabel.TEXT, text="Примечание")
    after_text = add_table(doc)
    captions = table_captions(doc)
    assert after_heading.self_ref not in captions
    assert after_text.self_ref not in captions


def test_table_without_caption_and_neighbour_gets_none():
    doc = DoclingDocument(name="test")
    add_table(doc)
    assert table_captions(doc) == {}


def test_caption_goes_first_in_a_chunk_without_it():
    doc = DoclingDocument(name="test")
    add_table(doc, CAPTION)
    second = add_table(doc)
    result = with_caption(chunk("| -/12 | -/24 |", second), table_captions(doc))
    assert result.text == f"{CAPTION}\n| -/12 | -/24 |"


def test_chunk_that_already_has_the_caption_is_unchanged():
    doc = DoclingDocument(name="test")
    table = add_table(doc, CAPTION)
    original = chunk(f"{CAPTION}\n| -/12 |", table)
    assert with_caption(original, table_captions(doc)) is original


def test_chunk_without_tables_is_unchanged():
    doc = DoclingDocument(name="test")
    add_table(doc, CAPTION)
    text = doc.add_text(label=DocItemLabel.TEXT, text="Осмотр производится")
    original = chunk("Осмотр производится", text)
    assert with_caption(original, table_captions(doc)) is original
