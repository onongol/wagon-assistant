from collections.abc import Sequence

from langchain_core.documents import Document
from langchain_core.messages import BaseMessage, ToolMessage
from pydantic import BaseModel, ConfigDict

from app.indexing.chunk_ids import chunk_id

SEARCH_TOOL = "search_docs"


class Source(BaseModel):
    model_config = ConfigDict(frozen=True)

    document: str
    page: int
    page_end: int

    @property
    def place(self) -> str:
        pages = f"{self.page}"
        if self.page_end != self.page:
            pages += f"–{self.page_end}"
        return f"{self.document}, стр. {pages}"

    @property
    def label(self) -> str:
        return f"[{self.place}]"

    def overlaps(self, other: Source) -> bool:
        return (
            self.document == other.document
            and self.page <= other.page_end
            and other.page <= self.page_end
        )


class FoundSource(Source):
    id: str

    @property
    def heading(self) -> str:
        return f"[{self.id}] {self.place}"


def source_of(chunk: Document) -> Source:
    meta = chunk.metadata
    return Source(document=meta["source"], page=meta["page"], page_end=meta["page_end"])


def found_source_of(chunk: Document) -> FoundSource:
    return FoundSource(id=chunk_id(chunk), **source_of(chunk).model_dump())


def found_sources(messages: Sequence[BaseMessage]) -> dict[str, Source]:
    found = {}
    for message in messages:
        if not (
            isinstance(message, ToolMessage)
            and message.name == SEARCH_TOOL
            and message.artifact
        ):
            continue
        content = message.artifact.get("structured_content") or {}
        for item in content.get("sources", []):
            found[item["id"]] = Source.model_validate(item)
    return found
