from types import SimpleNamespace

import pytest

from app.api import dependencies
from app.api.dependencies import get_callbacks


@pytest.fixture
def created(monkeypatch):
    calls = []

    def fake_handler(**kwargs):
        calls.append(kwargs)
        return "handler"

    monkeypatch.setattr(dependencies, "CallbackHandler", fake_handler)
    return calls


def make_request(public_key):
    return SimpleNamespace(state=SimpleNamespace(langfuse_public_key=public_key))


def test_no_callbacks_without_langfuse(created):
    assert get_callbacks(make_request(None)) == []
    assert created == []


def test_one_handler_for_the_configured_project(created):
    assert get_callbacks(make_request("pk-lf-public")) == ["handler"]
    assert created == [{"public_key": "pk-lf-public"}]


def test_each_request_gets_its_own_handler(created):
    get_callbacks(make_request("pk-lf-public"))
    get_callbacks(make_request("pk-lf-public"))
    assert len(created) == 2
