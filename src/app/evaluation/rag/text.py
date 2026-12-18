import re

from app.search.citations import UNSUPPORTED

REFUSAL = re.compile(
    r"не найден|не нашл|не знаю|нет (?:информации|данных|сведений)", re.IGNORECASE
)
SENTENCE_BREAK = re.compile(r"(?<=[.!?…])\s+|\n+")
BRACKETS = re.compile(r"\[[^\[\]]*\]")


def without_citations(text: str) -> str:
    return BRACKETS.sub("", text).replace(UNSUPPORTED, "")


def cyrillic_share(text: str) -> float:
    letters = [ch.lower() for ch in without_citations(text) if ch.isalpha()]
    if not letters:
        return 0.0
    return sum("а" <= ch <= "я" or ch == "ё" for ch in letters) / len(letters)


def count_sentences(text: str) -> int:
    parts = SENTENCE_BREAK.split(without_citations(text))
    return sum(any(ch.isalpha() for ch in part) for part in parts)
