import re
from types import SimpleNamespace

from app.api.dependencies import get_tracing
from app.tracing.client import Tracing


def make_request(public_key):
    return SimpleNamespace(state=SimpleNamespace(langfuse_public_key=public_key))


def test_no_tracing_without_langfuse(handlers):
    assert get_tracing(make_request(None)) == Tracing()
    assert handlers == []


def test_handler_joins_the_new_trace(handlers):
    tracing = get_tracing(make_request("pk-lf-public"))
    assert re.fullmatch(r"[0-9a-f]{32}", tracing.trace_id)
    assert tracing.callbacks == ["handler"]
    assert handlers == [
        {"public_key": "pk-lf-public", "trace_context": {"trace_id": tracing.trace_id}}
    ]


def test_each_request_gets_its_own_trace(handlers):
    first = get_tracing(make_request("pk-lf-public"))
    second = get_tracing(make_request("pk-lf-public"))
    assert first.trace_id != second.trace_id
    assert len(handlers) == 2
