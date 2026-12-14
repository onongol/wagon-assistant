import uuid
from collections.abc import Sequence

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from app.monitoring.db.save import Answer
from app.search.sources import CitationCheck


def to_answer(
    thread_id: str,
    question: str,
    turn: Sequence[BaseMessage],
    model: str,
    seconds: float,
    citations: CitationCheck,
) -> Answer:
    usage = [
        m.usage_metadata for m in turn if isinstance(m, AIMessage) and m.usage_metadata
    ]
    return Answer(
        id=uuid.uuid4(),
        thread_id=thread_id,
        question=question,
        answer=turn[-1].text,
        model=model,
        response_time=seconds,
        input_tokens=sum(u["input_tokens"] for u in usage),
        output_tokens=sum(u["output_tokens"] for u in usage),
        search_calls=sum(
            isinstance(m, ToolMessage) and m.name == "search_docs" for m in turn
        ),
        citations=len(citations.citations),
        unsupported_citations=len(citations.unsupported),
    )
