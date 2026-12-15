import re
from collections.abc import Iterable, Mapping, Sequence

from langchain_core.messages import BaseMessage
from pydantic import BaseModel, ConfigDict

from app.indexing.chunk_ids import CITATION_ID
from app.search.sources import Source, found_sources

SEPARATOR = r"\s*[,;]\s*"
CITED_IDS = rf"\[\s*(?P<ids>{CITATION_ID}(?:{SEPARATOR}{CITATION_ID})*)\s*\]"
PAGE_OR_CLAUSE = r"\b(?:стр\.?|с\.|п\.|пункт\w*)\s*\d"
ID_SEPARATOR = re.compile(SEPARATOR)
UNSUPPORTED = "(источник не подтверждён)"


class CitedAnswer(BaseModel):
    model_config = ConfigDict(frozen=True)

    text: str
    citations: list[str]
    sources: list[Source]
    unsupported: list[str]


def _name_pattern(document: str) -> str:
    return r"\s+".join(re.escape(word) for word in document.split())


def citation_pattern(documents: Iterable[str]) -> re.Pattern[str]:
    marks = [PAGE_OR_CLAUSE, *(_name_pattern(d) for d in sorted(set(documents)))]
    written = rf"\[[^\[\]]*(?:{'|'.join(marks)})[^\[\]]*\]"
    return re.compile(rf"{CITED_IDS}|(?P<written>{written})", re.IGNORECASE)


def _unique[T](items: Iterable[T]) -> list[T]:
    return list(dict.fromkeys(items))


def _cited(match: re.Match[str]) -> list[str]:
    if match["written"]:
        return [" ".join(match["written"].split())]
    return ID_SEPARATOR.split(match["ids"].lower())


def _render(match: re.Match[str], found: Mapping[str, Source]) -> str:
    if match["written"]:
        return f"{match['written']} {UNSUPPORTED}"

    labels = (found[c].label if c in found else UNSUPPORTED for c in _cited(match))
    return " ".join(_unique(labels))


def cite(messages: Sequence[BaseMessage], answer: str) -> CitedAnswer:
    found = found_sources(messages)
    pattern = citation_pattern(source.document for source in found.values())
    citations = _unique(c for m in pattern.finditer(answer) for c in _cited(m))

    return CitedAnswer(
        text=pattern.sub(lambda match: _render(match, found), answer),
        citations=citations,
        sources=_unique(found[c] for c in citations if c in found),
        unsupported=[c for c in citations if c not in found],
    )
