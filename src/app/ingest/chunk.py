import hashlib
import json
from collections import Counter
from functools import cache

from docling_core.transforms.chunker.hierarchical_chunker import (
    ChunkingDocSerializer,
    ChunkingSerializerProvider,
)
from docling_core.transforms.chunker.hybrid_chunker import HybridChunker
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from docling_core.transforms.serializer.markdown import MarkdownTableSerializer
from docling_core.types.doc import DoclingDocument
from langchain_core.documents import Document

from app.ingest.clauses import chunk_clauses
from app.ingest.tables import table_captions, with_caption

TOKENIZER = "Qwen/Qwen3-Embedding-4B"
TOKENIZER_REVISION = "5cf2132abc99cad020ac570b19d031efec650f2b"
MAX_TOKENS = 384
SKIPPED_SECTIONS = {"содержание"}
ID_LENGTH = 32


class _MarkdownTables(ChunkingSerializerProvider):
    def get_serializer(self, doc: DoclingDocument) -> ChunkingDocSerializer:
        return ChunkingDocSerializer(
            doc=doc, table_serializer=MarkdownTableSerializer()
        )


@cache
def _chunker() -> HybridChunker:
    tokenizer = HuggingFaceTokenizer.from_pretrained(
        TOKENIZER, max_tokens=MAX_TOKENS, revision=TOKENIZER_REVISION
    )
    return HybridChunker(tokenizer=tokenizer, serializer_provider=_MarkdownTables())


def chunk_key(source: str, content: str, repeat: int = 0) -> str:
    key = json.dumps([source, content, repeat], ensure_ascii=False)
    return hashlib.sha256(key.encode()).hexdigest()[:ID_LENGTH]


def _skipped(pages: list[int], headings: list[str]) -> bool:
    return not pages or any(h.strip().lower() in SKIPPED_SECTIONS for h in headings)


def chunk_document(doc: DoclingDocument, source: str) -> list[Document]:
    """Split a parsed document into chunks with citation metadata.

    Chunks start with their section headings, keep tables as Markdown with the
    table caption in every part of the table and list their clause numbers
    ("2.8.3") in `clauses`; `position` is the chunk's place in the document.
    The id depends on the source and the text, not on the position, so it
    survives changes elsewhere in the document; a repeated text gets its
    repeat number in the key. Tables of contents and chunks without pages
    are skipped.
    """
    chunker = _chunker()
    chunks: list[Document] = []
    captions = table_captions(doc)
    seen: Counter[str] = Counter()

    for chunk in chunker.chunk(doc):
        pages = sorted({p.page_no for item in chunk.meta.doc_items for p in item.prov})
        headings = chunk.meta.headings or []

        if _skipped(pages, headings):
            continue

        section = " / ".join(headings)
        position = len(chunks)
        previous = chunks[-1] if chunks else None
        clauses = chunk_clauses(chunk.text, section, previous)
        chunk = with_caption(chunk, captions)
        content = chunker.contextualize(chunk)
        repeat = seen[content]
        seen[content] += 1

        chunks.append(
            Document(
                id=chunk_key(source, content, repeat),
                page_content=content,
                metadata={
                    "source": source,
                    "position": position,
                    "section": section,
                    "page": pages[0],
                    "page_end": pages[-1],
                    "clauses": clauses,
                },
            )
        )
    return chunks
