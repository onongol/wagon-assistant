from collections.abc import Sequence
from typing import Any

from langchain_core.documents import Document
from langchain_core.messages import BaseMessage, ToolMessage

from app.indexing.chunk_ids import citation_id
from app.search.sources import Source, source_of

SEARCH_TOOL = "search_docs"
SOURCES_KEY = "sources"
# langchain-mcp-adapters puts the tool's structuredContent here in the artifact
ARTIFACT_KEY = "structured_content"


class FoundSource(Source):
    id: str

    @property
    def heading(self) -> str:
        return f"[{self.id}] {self.place}"


def found_source_of(chunk: Document) -> FoundSource:
    return FoundSource(id=citation_id(chunk), **dict(source_of(chunk)))


def structured_content(found: Sequence[FoundSource]) -> dict[str, Any]:
    return {SOURCES_KEY: [source.model_dump() for source in found]}


def search_messages(messages: Sequence[BaseMessage]) -> list[ToolMessage]:
    return [m for m in messages if isinstance(m, ToolMessage) and m.name == SEARCH_TOOL]


def found_sources(messages: Sequence[BaseMessage]) -> dict[str, Source]:
    found = {}
    for message in search_messages(messages):
        content = (message.artifact or {}).get(ARTIFACT_KEY) or {}
        for item in content.get(SOURCES_KEY, []):
            found[FoundSource.model_validate(item).id] = Source.model_validate(item)
    return found
