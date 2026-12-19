from collections.abc import Sequence
from dataclasses import dataclass, fields

from langchain_core.messages import BaseMessage, ToolMessage

from app.agent import AgentResult
from app.evaluation.questions import Question
from app.evaluation.rag.text import REFUSAL, count_sentences, cyrillic_share
from app.search.citations import CitedAnswer
from app.search.sources import SEARCH_TOOL, found_sources

MIN_CYRILLIC = 0.5


@dataclass(frozen=True)
class Violations:
    no_search: bool
    not_russian: bool
    no_chunks: bool
    refused_found: bool
    unsupported: bool


@dataclass(frozen=True)
class Checks:
    unsupported_citations: list[str]
    searches: int
    found: bool
    refused: bool
    russian: bool
    sentences: int
    citations: int
    hit: bool
    retrieved_hit: bool

    def violations(self) -> Violations:
        return Violations(
            no_search=self.searches == 0,
            not_russian=not self.russian,
            no_chunks=not self.found and not self.refused,
            refused_found=self.retrieved_hit and self.refused,
            unsupported=bool(self.unsupported_citations),
        )


VIOLATIONS = tuple(f.name for f in fields(Violations))


def check_answer(
    question: Question, cited: CitedAnswer, searches: Sequence[BaseMessage]
) -> Checks:
    target = question.target
    found = found_sources(searches).values()

    return Checks(
        unsupported_citations=list(cited.unsupported),
        searches=len(searches),
        found=bool(found),
        refused=bool(REFUSAL.search(cited.text)),
        russian=cyrillic_share(cited.text) >= MIN_CYRILLIC,
        sentences=count_sentences(cited.text),
        citations=len(cited.citations),
        hit=any(target.overlaps(s) for s in cited.sources),
        retrieved_hit=any(target.overlaps(s) for s in found),
    )


def search_results(result: AgentResult) -> list[ToolMessage]:
    return [
        m
        for m in result.messages
        if isinstance(m, ToolMessage) and m.name == SEARCH_TOOL
    ]
