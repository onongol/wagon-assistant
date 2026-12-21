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


def citation_id(chunk: Document) -> str:
    if not chunk.id:
        raise ValueError("Chunk has no id")
    if not STORED_ID.fullmatch(chunk.id):
        raise ValueError(
            f"Chunk id {chunk.id!r} is not a content hash: re-run `make ingest`"
        )
    return chunk.id[:CITATION_LENGTH]
