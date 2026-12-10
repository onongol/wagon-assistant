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


def chunk_document(doc: DoclingDocument, source: str) -> list[Document]:
    """Split a parsed document into chunks with citation metadata.

    Each chunk's text starts with its section headings. Tables are written as
    Markdown. Chunks without page numbers are skipped, since they cannot be
    cited.
    """
    chunker = _chunker()
    chunks: list[Document] = []
    for chunk in chunker.chunk(doc):
        pages = sorted({p.page_no for item in chunk.meta.doc_items for p in item.prov})
        if not pages:
            continue
        chunks.append(
            Document(
                id=f"{source}:{len(chunks)}",
                page_content=chunker.contextualize(chunk),
                metadata={
                    "source": source,
                    "section": " / ".join(chunk.meta.headings or []),
                    "page": pages[0],
                    "page_end": pages[-1],
                },
            )
        )
    return chunks
