import re
from collections.abc import Sequence

from langchain_core.documents import Document
from langchain_core.messages import BaseMessage, ToolMessage
from pydantic import BaseModel, ConfigDict

CITATION = re.compile(
    r"\[(?P<document>[^\[\]]+?),\s*стр\.\s*"
    r"(?P<page>\d+)(?:\s*[–-]\s*(?P<page_end>\d+))?\]"
)


class Source(BaseModel):
    model_config = ConfigDict(frozen=True)

    document: str
    page: int
    page_end: int

    @property
    def label(self) -> str:
        pages = f"{self.page}"
        if self.page_end != self.page:
            pages += f"–{self.page_end}"
        return f"[{self.document}, стр. {pages}]"


def source_of(chunk: Document) -> Source:
    meta = chunk.metadata
    return Source(document=meta["source"], page=meta["page"], page_end=meta["page_end"])


def _found_sources(messages: Sequence[BaseMessage]) -> list[Source]:
    return [
        Source.model_validate(source)
        for message in messages
        if isinstance(message, ToolMessage)
        and message.name == "search_docs"
        and message.artifact
        for source in message.artifact["structured_content"]["sources"]
    ]


def _citations(answer: str) -> list[Source]:
    return [
        Source(
            document=match["document"],
            page=int(match["page"]),
            page_end=int(match["page_end"] or match["page"]),
        )
        for match in CITATION.finditer(answer)
    ]


def _same_document(first: str, second: str) -> bool:
    return " ".join(first.split()).casefold() == " ".join(second.split()).casefold()


def _supports(source: Source, citation: Source) -> bool:
    return (
        _same_document(source.document, citation.document)
        and source.page <= citation.page_end
        and citation.page <= source.page_end
    )


def cited_sources(messages: Sequence[BaseMessage], answer: str) -> list[Source]:
    found = list(dict.fromkeys(_found_sources(messages)))
    cited = []

    for citation in _citations(answer):
        for source in found:
            if source not in cited and _supports(source, citation):
                cited.append(source)

    return cited
