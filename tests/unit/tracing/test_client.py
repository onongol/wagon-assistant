import pytest

from app.tracing import client
from app.tracing.client import get_langfuse
from app.tracing.config import LangfuseSettings


@pytest.fixture
def created(monkeypatch):
    calls = []

    def fake_langfuse(**kwargs):
        calls.append(kwargs)
        return "langfuse"

    monkeypatch.setattr(client, "Langfuse", fake_langfuse)
    return calls


def make_settings(**overrides):
    return LangfuseSettings(_env_file=None, **overrides)


@pytest.mark.parametrize(
    "keys",
    [
        {},
        {"public_key": "pk-lf-public"},
        {"secret_key": "sk-lf-secret"},
        {"public_key": "", "secret_key": ""},
        {"public_key": "pk-lf-public", "secret_key": ""},
        {"public_key": "", "secret_key": "sk-lf-secret"},
    ],
)
def test_no_client_without_both_keys(created, keys):
    assert get_langfuse(make_settings(**keys)) is None
    assert created == []


def test_client_gets_keys_and_base_url(created):
    settings = make_settings(
        public_key="pk-lf-public",
        secret_key="sk-lf-secret",
        base_url="https://us.cloud.langfuse.com",
    )
    assert get_langfuse(settings) == "langfuse"
    assert created == [
        {
            "public_key": "pk-lf-public",
            "secret_key": "sk-lf-secret",
            "base_url": "https://us.cloud.langfuse.com",
        }
    ]
