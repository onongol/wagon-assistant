from types import SimpleNamespace

import pytest
from docling.datamodel.base_models import ConversionStatus
from docling_core.types.doc import (
    BoundingBox,
    DocItemLabel,
    DoclingDocument,
    ProvenanceItem,
    Size,
)

from app.ingest import parse


class FakeConverter:
    def __init__(self):
        self.status = ConversionStatus.SUCCESS
        self.calls = 0

    def convert(self, file):
        self.calls += 1
        doc = DoclingDocument(name=file.stem)
        doc.add_page(page_no=3, size=Size(width=100, height=100))
        doc.add_text(
            label=DocItemLabel.TEXT,
            text="Колесные пары",
            prov=ProvenanceItem(
                page_no=3,
                bbox=BoundingBox(l=0, t=0, r=10, b=10),
                charspan=(0, 13),
            ),
        )
        return SimpleNamespace(document=doc, status=self.status)


@pytest.fixture
def converter(monkeypatch):
    converter = FakeConverter()
    monkeypatch.setattr(parse, "_converter", lambda: converter)
    return converter


@pytest.fixture
def pdf(tmp_path):
    file = tmp_path / "doc.pdf"
    file.write_bytes(b"first version")
    return file


@pytest.fixture
def parsed_dir(tmp_path):
    return tmp_path / "parsed"


def test_second_call_loads_the_same_document_from_cache(converter, pdf, parsed_dir):
    parsed = parse.parse_document(pdf, parsed_dir)
    cached = parse.parse_document(pdf, parsed_dir)
    assert converter.calls == 1
    assert cached == parsed
    assert cached.texts[0].prov[0].page_no == 3


def test_changed_pdf_is_parsed_again(converter, pdf, parsed_dir):
    parse.parse_document(pdf, parsed_dir)
    pdf.write_bytes(b"second version")
    parse.parse_document(pdf, parsed_dir)
    assert converter.calls == 2


@pytest.mark.parametrize("updated", ["docling", "docling-core"])
def test_parser_update_parses_again(converter, pdf, parsed_dir, monkeypatch, updated):
    versions = {"docling": "1.0", "docling-core": "1.0"}
    monkeypatch.setattr(parse, "version", versions.__getitem__)
    parse.parse_document(pdf, parsed_dir)
    versions[updated] = "2.0"
    parse.parse_document(pdf, parsed_dir)
    assert converter.calls == 2


def test_partial_result_is_not_cached(converter, pdf, parsed_dir):
    converter.status = ConversionStatus.PARTIAL_SUCCESS
    parse.parse_document(pdf, parsed_dir)
    parse.parse_document(pdf, parsed_dir)
    assert converter.calls == 2
    assert not parsed_dir.exists()
