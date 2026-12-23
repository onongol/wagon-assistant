from pathlib import Path

from app.ingest import chunker
from app.ingest.document import ListedDocument


def test_chunker_parses_the_listed_file_of_the_source(monkeypatch):
    parsed = []

    def parse_document(file):
        parsed.append(file)
        return {"file": file.name, "marked": False}

    monkeypatch.setattr(chunker, "parse_document", parse_document)
    monkeypatch.setattr(
        chunker, "mark_page_furniture", lambda document: document.update(marked=True)
    )
    monkeypatch.setattr(
        chunker,
        "chunk_document",
        lambda document, source: [(document["file"], document["marked"], source)],
    )
    docs = [
        ListedDocument(file=Path("a.pdf"), source="ПР НК В.1"),
        ListedDocument(file=Path("b.pdf"), source="ЦВ-944"),
    ]

    chunks = chunker.build_chunker(docs)("ЦВ-944")

    assert parsed == [Path("b.pdf")]
    assert chunks == [("b.pdf", True, "ЦВ-944")]
