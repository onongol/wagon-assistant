import uuid

from langchain_core.messages import AIMessage, BaseMessage

from app.agent import AgentError, AgentResult
from app.monitoring.db.save import Answer, LlmCall
from app.search.citations import CitedAnswer
from app.search.docs_tool import search_messages


def model_stop_reason(message: BaseMessage) -> str | None:
    """Read why the model stopped: Gemini and Ollama use different keys."""
    metadata = message.response_metadata
    return metadata.get("normalized_finish_reason") or metadata.get("done_reason")


def to_answer(
    outcome: AgentResult | AgentError,
    *,
    thread_id: str,
    question: str,
    model: str,
    trace_id: str | None,
) -> Answer:
    """Build the `answers` row of a turn; after an `AgentError` it has no answer."""
    messages = outcome.messages
    cited: CitedAnswer | None
    if isinstance(outcome, AgentError):
        cited, stop_reason = None, outcome.stop_reason
    else:
        cited, stop_reason = outcome.cited, model_stop_reason(messages[-1])

    model_messages = [m for m in messages if isinstance(m, AIMessage)]
    usage = [m.usage_metadata for m in model_messages if m.usage_metadata]
    return Answer(
        id=uuid.uuid4(),
        thread_id=thread_id,
        question=question,
        answer=cited.text if cited else None,
        model=model,
        response_time=outcome.seconds,
        input_tokens=sum(u["input_tokens"] for u in usage),
        output_tokens=sum(u["output_tokens"] for u in usage),
        model_calls=len(model_messages),
        search_calls=len(search_messages(messages)),
        citations=len(cited.citations) if cited else 0,
        unsupported_citations=len(cited.unsupported) if cited else 0,
        stop_reason=stop_reason,
        trace_id=trace_id,
        llm_calls=tuple(
            LlmCall(
                step=step,
                input_tokens=call.input_tokens,
                output_tokens=call.output_tokens,
                seconds=call.seconds,
                has_tool_calls=call.has_tool_calls,
            )
            for step, call in enumerate(outcome.model_calls, start=1)
        ),
    )
