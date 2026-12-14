import hashlib
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence

from langchain_core.documents import Document
from langchain_core.messages import BaseMessage, ToolMessage
from pydantic import BaseModel, ConfigDict, Field

ID_LENGTH = 6
ID = rf"[0-9a-f]{{{ID_LENGTH}}}"
CITED_IDS = rf"\[\s*(?P<ids>{ID}(?:\s*[,;]\s*{ID})*)\s*\]"
PAGE_OR_CLAUSE = r"\b(?:стр\.?|с\.|п\.|пункт\w*)\s*\d"
ID_SEPARATOR = re.compile(r"\s*[,;]\s*")
UNSUPPORTED = "(источник не подтверждён)"
ELLIPSIS = re.compile(r"\.{3,}|…")
QUOTE_MARKS = " «»\"„“”'"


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


class FoundSource(Source):
    id: str
    text: str

    @property
    def heading(self) -> str:
        return f"[{self.id}] {self.place}"


def chunk_id(chunk: Document) -> str:
    return hashlib.sha256(str(chunk.id).encode()).hexdigest()[:ID_LENGTH]


def source_of(chunk: Document) -> Source:
    meta = chunk.metadata
    return Source(document=meta["source"], page=meta["page"], page_end=meta["page_end"])


def found_source_of(chunk: Document) -> FoundSource:
    return FoundSource(
        id=chunk_id(chunk), text=chunk.page_content, **source_of(chunk).model_dump()
    )


def _found_items(messages: Sequence[BaseMessage]) -> Iterator[dict]:
    for message in messages:
        if (
            isinstance(message, ToolMessage)
            and message.name == "search_docs"
            and message.artifact
        ):
            content = message.artifact.get("structured_content") or {}
            yield from content.get("sources", [])


def found_sources(messages: Sequence[BaseMessage]) -> dict[str, Source]:
    return {item["id"]: Source.model_validate(item) for item in _found_items(messages)}


def _normalized(text: str) -> str:
    return " ".join(text.casefold().replace("ё", "е").split())


def quoted(quote: str, text: str) -> bool:
    parts = [_normalized(part.strip(QUOTE_MARKS)) for part in ELLIPSIS.split(quote)]
    parts = [part for part in parts if part]
    return bool(parts) and all(part in _normalized(text) for part in parts)


def supports(source: Source, citation: Source) -> bool:
    return (
        source.document == citation.document
        and source.page <= citation.page_end
        and citation.page <= source.page_end
    )


def _name_pattern(document: str) -> str:
    return r"\s+".join(re.escape(word) for word in document.split())


def citation_pattern(documents: Iterable[str]) -> re.Pattern[str]:
    marks = [PAGE_OR_CLAUSE, *(_name_pattern(d) for d in sorted(set(documents)))]
    written = rf"\[[^\[\]]*(?:{'|'.join(marks)})[^\[\]]*\]"
    return re.compile(rf"{CITED_IDS}|(?P<written>{written})", re.IGNORECASE)


class CitedAnswer(BaseModel):
    model_config = ConfigDict(frozen=True)

    text: str
    citations: list[str]
    sources: list[Source]
    unsupported: list[str]
    unquoted: list[str] = Field(default_factory=list)


def cite(
    messages: Sequence[BaseMessage],
    answer: str,
    quotes: Mapping[str, Sequence[str]] | None = None,
) -> CitedAnswer:
    found = found_sources(messages)
    texts = {item["id"]: item.get("text", "") for item in _found_items(messages)}
    cited: list[tuple[str, Source | None]] = []

    def render(match: re.Match[str]) -> str:
        if match["written"]:
            cited.append((" ".join(match["written"].split()), None))
            return f"{match['written']} {UNSUPPORTED}"

        ids = ID_SEPARATOR.split(match["ids"].lower())
        cited.extend((cited_id, found.get(cited_id)) for cited_id in ids)
        return " ".join(
            dict.fromkeys(found[i].label if i in found else UNSUPPORTED for i in ids)
        )

    pattern = citation_pattern(source.document for source in found.values())
    text = pattern.sub(render, answer)
    backed = dict.fromkeys(c for c, source in cited if source)
    unquoted = []
    if quotes is not None:
        quotes = {cited_id.lower(): given for cited_id, given in quotes.items()}
        unquoted = [
            cited_id
            for cited_id in backed
            if not quotes.get(cited_id)
            or not all(quoted(q, texts[cited_id]) for q in quotes[cited_id])
        ]
    return CitedAnswer(
        text=text,
        citations=list(dict.fromkeys(citation for citation, _ in cited)),
        sources=list(dict.fromkeys(source for _, source in cited if source)),
        unsupported=list(dict.fromkeys(c for c, source in cited if source is None)),
        unquoted=unquoted,
    )
