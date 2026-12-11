import re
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

TOKENIZER = "Qwen/Qwen3-Embedding-4B"
TOKENIZER_REVISION = "5cf2132abc99cad020ac570b19d031efec650f2b"
MAX_TOKENS = 384
SKIPPED_SECTIONS = {"содержание"}

CLAUSE = re.compile(r"^(?:- )?(\d+(?:\.\d+)+)\.?(?=\s)", re.MULTILINE)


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


def _skipped(pages: list[int], headings: list[str]) -> bool:
    return not pages or any(h.strip().lower() in SKIPPED_SECTIONS for h in headings)


def _clauses(text: str, section: str, previous: Document | None) -> list[str]:
    clauses = CLAUSE.findall(text)
    continues = (
        previous is not None
        and previous.metadata["section"] == section
        and previous.metadata["clauses"]
        and not CLAUSE.match(text.lstrip())
    )

    if continues:
        clauses.insert(0, previous.metadata["clauses"][-1])

    return clauses


def chunk_document(doc: DoclingDocument, source: str) -> list[Document]:
    """Split a parsed document into chunks with citation metadata.

    Chunks start with their section headings, keep tables as Markdown and list
    their clause numbers ("2.8.3") in `clauses`; `position` is the chunk's
    place in the document. Tables of contents and chunks without pages are
    skipped.
    """
    chunker = _chunker()
    chunks: list[Document] = []

    for chunk in chunker.chunk(doc):
        pages = sorted({p.page_no for item in chunk.meta.doc_items for p in item.prov})
        headings = chunk.meta.headings or []

        if _skipped(pages, headings):
            continue

        section = " / ".join(headings)
        position = len(chunks)
        previous = chunks[-1] if chunks else None
        clauses = _clauses(chunk.text, section, previous)

        chunks.append(
            Document(
                id=f"{source}:{position}",
                page_content=chunker.contextualize(chunk),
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
