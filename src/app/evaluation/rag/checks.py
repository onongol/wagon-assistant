from collections.abc import Sequence
from dataclasses import dataclass, fields

from langchain_core.messages import BaseMessage, ToolMessage

from app.agent import AgentResult
from app.evaluation.questions import NoAnswerQuestion, Question
from app.evaluation.rag.text import REFUSAL, count_sentences, cyrillic_share
from app.search.citations import CitedAnswer
from app.search.docs_tool import found_sources, search_messages

MIN_CYRILLIC = 0.5


@dataclass(frozen=True)
class Violations:
    no_search: bool
    not_russian: bool
    no_chunks: bool
    refused_found: bool
    unsupported: bool
    answered_no_answer: bool


@dataclass(frozen=True)
class Checks:
    answerable: bool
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
            answered_no_answer=not self.answerable and not self.refused,
        )


VIOLATIONS = tuple(f.name for f in fields(Violations))


def check_answer(
    question: Question | NoAnswerQuestion,
    cited: CitedAnswer,
    searches: Sequence[BaseMessage],
) -> Checks:
    target = question.target
    found = found_sources(searches).values()

    return Checks(
        answerable=target is not None,
        unsupported_citations=list(cited.unsupported),
        searches=len(searches),
        found=bool(found),
        refused=bool(REFUSAL.search(cited.text)),
        russian=cyrillic_share(cited.text) >= MIN_CYRILLIC,
        sentences=count_sentences(cited.text),
        citations=len(cited.citations),
        hit=target is not None and any(target.overlaps(s) for s in cited.sources),
        retrieved_hit=target is not None and any(target.overlaps(s) for s in found),
    )


def search_results(result: AgentResult) -> list[ToolMessage]:
    return search_messages(result.messages)
