import re
from collections.abc import Iterable

from app.indexing.chunk_ids import CITATION_ID_PATTERN

IDS_GROUP = "ids"
WRITTEN_GROUP = "written"
SEPARATOR = r"\s*[,;]\s*"
ID_LIST = rf"{CITATION_ID_PATTERN}(?:{SEPARATOR}{CITATION_ID_PATTERN})*"
CITED_IDS = rf"\[\s*(?P<{IDS_GROUP}>{ID_LIST})\s*\]"
PAGE_OR_CLAUSE = r"\b(?:стр\.?|с\.|п\.|пункт\w*)\s*\d"
ID_SEPARATOR = re.compile(SEPARATOR)


def _name_pattern(document: str) -> str:
    return r"\s+".join(re.escape(word) for word in document.split())


def citation_pattern(documents: Iterable[str]) -> re.Pattern[str]:
    names = sorted({d for d in documents if d.strip()})
    marks = [PAGE_OR_CLAUSE, *(_name_pattern(d) for d in names)]
    written = rf"\[[^\[\]]*(?:{'|'.join(marks)})[^\[\]]*\]"
    return re.compile(rf"{CITED_IDS}|(?P<{WRITTEN_GROUP}>{written})", re.IGNORECASE)
