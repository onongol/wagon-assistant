import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from langchain_core.messages import BaseMessage
from pydantic import BaseModel, ConfigDict

from app.search.citation_patterns import (
    ID_SEPARATOR,
    IDS_GROUP,
    WRITTEN_GROUP,
    citation_pattern,
)
from app.search.docs_tool import found_sources
from app.search.sources import Source

UNSUPPORTED = "(источник не подтверждён)"


class CitedAnswer(BaseModel):
    model_config = ConfigDict(frozen=True)

    text: str
    citations: tuple[str, ...]
    sources: tuple[Source, ...]
    unsupported: tuple[str, ...]


def _unique[T](items: Iterable[T]) -> tuple[T, ...]:
    return tuple(dict.fromkeys(items))


class Citation(Protocol):
    @property
    def keys(self) -> tuple[str, ...]: ...

    def sources(self, found: Mapping[str, Source]) -> list[Source]: ...

    def unsupported(self, found: Mapping[str, Source]) -> list[str]: ...

    def render(self, found: Mapping[str, Source]) -> str: ...


@dataclass(frozen=True)
class IdCitation:
    ids: tuple[str, ...]

    @property
    def keys(self) -> tuple[str, ...]:
        return self.ids

    def sources(self, found: Mapping[str, Source]) -> list[Source]:
        return [found[i] for i in self.ids if i in found]

    def unsupported(self, found: Mapping[str, Source]) -> list[str]:
        return [i for i in self.ids if i not in found]

    def render(self, found: Mapping[str, Source]) -> str:
        labels = (found[i].label if i in found else UNSUPPORTED for i in self.ids)
        return " ".join(_unique(labels))


@dataclass(frozen=True)
class WrittenCitation:
    """A reference the model wrote by hand: never supported, whatever was found."""

    text: str

    @property
    def keys(self) -> tuple[str, ...]:
        return (" ".join(self.text.split()),)

    def sources(self, found: Mapping[str, Source]) -> list[Source]:
        return []

    def unsupported(self, found: Mapping[str, Source]) -> list[str]:
        return list(self.keys)

    def render(self, found: Mapping[str, Source]) -> str:
        return f"{self.text} {UNSUPPORTED}"


def _parse(match: re.Match[str]) -> Citation:
    if match[WRITTEN_GROUP]:
        return WrittenCitation(match[WRITTEN_GROUP])
    return IdCitation(tuple(ID_SEPARATOR.split(match[IDS_GROUP].lower())))


def cite(messages: Sequence[BaseMessage], answer: str) -> CitedAnswer:
    found = found_sources(messages)
    pattern = citation_pattern(source.document for source in found.values())
    citations = [_parse(match) for match in pattern.finditer(answer)]
    rendered = iter([citation.render(found) for citation in citations])

    text = pattern.sub(lambda _: next(rendered), answer)
    keys = _unique(key for c in citations for key in c.keys)
    sources = _unique(source for c in citations for source in c.sources(found))
    unsupported = _unique(key for c in citations for key in c.unsupported(found))

    return CitedAnswer(
        text=text, citations=keys, sources=sources, unsupported=unsupported
    )
