import uuid

from langchain_core.messages import AIMessage

from app.agent import AgentResult
from app.monitoring.db.save import Answer
from app.search.docs_tool import search_messages


def to_answer(
    result: AgentResult,
    *,
    thread_id: str,
    question: str,
    model: str,
    trace_id: str | None,
) -> Answer:
    messages, cited = result.messages, result.cited
    usage = [
        m.usage_metadata
        for m in messages
        if isinstance(m, AIMessage) and m.usage_metadata
    ]
    return Answer(
        id=uuid.uuid4(),
        thread_id=thread_id,
        question=question,
        answer=cited.text,
        model=model,
        response_time=result.seconds,
        input_tokens=sum(u["input_tokens"] for u in usage),
        output_tokens=sum(u["output_tokens"] for u in usage),
        search_calls=len(search_messages(messages)),
        citations=len(cited.citations),
        unsupported_citations=len(cited.unsupported),
        trace_id=trace_id,
    )
