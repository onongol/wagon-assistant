import hashlib
import json
import re

from langchain_core.documents import Document

STORED_LENGTH = 32
CITATION_LENGTH = 6
HEX = "[0-9a-f]"
STORED_ID = re.compile(rf"{HEX}{{{STORED_LENGTH}}}")
CITATION_ID_PATTERN = rf"{HEX}{{{CITATION_LENGTH}}}"


def make_chunk_id(source: str, content: str, repeat: int = 0) -> str:
    key = json.dumps([source, content, repeat], ensure_ascii=False)
    return hashlib.sha256(key.encode()).hexdigest()[:STORED_LENGTH]


def chunks_hash(chunks: list[Document]) -> str:
    """Hash the ordered ids and metadata of a document's chunks."""
    listed = [[_required_id(chunk), chunk.metadata] for chunk in chunks]
    key = json.dumps(listed, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(key.encode()).hexdigest()


def citation_id(chunk: Document) -> str:
    stored_id = _required_id(chunk)
    if not STORED_ID.fullmatch(stored_id):
        raise ValueError(
            f"Chunk id {stored_id!r} is not a content hash: re-run `make ingest`"
        )
    return stored_id[:CITATION_LENGTH]


def _required_id(chunk: Document) -> str:
    if not chunk.id:
        raise ValueError("Chunk has no id")
    return chunk.id
