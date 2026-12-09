from docling_core.types.doc import (
    BoundingBox,
    ContentLayer,
    DocItemLabel,
    DoclingDocument,
    ProvenanceItem,
    Size,
)

from app.ingest.furniture import mark_page_furniture


def make_doc(pages):
    doc = DoclingDocument(name="doc")
    for page in range(1, pages + 1):
        doc.add_page(page_no=page, size=Size(width=600, height=800))
    return doc


def add(doc, label, text, page):
    prov = ProvenanceItem(
        page_no=page, bbox=BoundingBox(l=0, t=0, r=10, b=10), charspan=(0, len(text))
    )
    content_layer = (
        ContentLayer.FURNITURE
        if label in (DocItemLabel.PAGE_HEADER, DocItemLabel.PAGE_FOOTER)
        else ContentLayer.BODY
    )
    return doc.add_text(label, text, prov=prov, content_layer=content_layer)


def test_text_repeated_on_many_pages_becomes_furniture():
    doc = make_doc(pages=3)
    headers = [add(doc, DocItemLabel.SECTION_HEADER, "ПР НК В.1", p) for p in (1, 2, 3)]
    section = add(doc, DocItemLabel.SECTION_HEADER, "1 Область применения", 1)
    mark_page_furniture(doc)
    assert {h.content_layer for h in headers} == {ContentLayer.FURNITURE}
    assert section.content_layer == ContentLayer.BODY


def test_text_repeated_on_few_pages_stays_in_body():
    doc = make_doc(pages=12)
    notes = [add(doc, DocItemLabel.SECTION_HEADER, "Примечание:", p) for p in (1, 5, 9)]
    mark_page_furniture(doc)
    assert {n.content_layer for n in notes} == {ContentLayer.BODY}


def test_text_matching_a_page_header_becomes_furniture():
    doc = make_doc(pages=12)
    add(doc, DocItemLabel.PAGE_HEADER, "ПР НК В.1", 1)
    header = add(doc, DocItemLabel.SECTION_HEADER, "ПР  НК\nВ.1", 2)
    mark_page_furniture(doc)
    assert header.content_layer == ContentLayer.FURNITURE


def test_number_matching_a_page_number_stays_in_body():
    doc = make_doc(pages=12)
    add(doc, DocItemLabel.PAGE_FOOTER, "12", 12)
    size = add(doc, DocItemLabel.TEXT, "12", 3)
    mark_page_furniture(doc)
    assert size.content_layer == ContentLayer.BODY
