from langchain_core.documents import Document

from app.indexing.sync import Chunker
from app.ingest.chunk import chunk_document
from app.ingest.document import ListedDocument
from app.ingest.furniture import mark_page_furniture
from app.ingest.parse import parse_document


def build_chunker(docs: list[ListedDocument]) -> Chunker:
    files = {doc.source: doc.file for doc in docs}

    def chunk(source: str) -> list[Document]:
        document = parse_document(files[source])
        mark_page_furniture(document)
        return chunk_document(document, source)

    return chunk
