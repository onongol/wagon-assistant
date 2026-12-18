import pytest
from pydantic import ValidationError


def test_provider_defaults_to_ollama(make_settings):
    settings = make_settings()
    assert settings.llm_provider == "ollama"
    assert settings.google_api_key is None


def test_unknown_provider_is_rejected(make_settings):
    with pytest.raises(ValidationError, match="llm_provider"):
        make_settings(llm_provider="openai")


def test_gemini_accepts_key(make_settings):
    settings = make_settings(llm_provider="gemini", google_api_key="key")
    assert settings.google_api_key.get_secret_value() == "key"


@pytest.mark.parametrize("value", [0, -1])
@pytest.mark.parametrize(
    "field",
    ["llm_timeout", "agent_timeout", "ollama_num_ctx", "gemini_embedding_dimensions"],
)
def test_numbers_must_be_positive(make_settings, field, value):
    with pytest.raises(ValidationError, match=field):
        make_settings(**{field: value})


def test_values_are_read_from_environment(make_settings, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GOOGLE_API_KEY", "key")
    monkeypatch.setenv("GEMINI_EMBEDDING_DIMENSIONS", "1536")
    settings = make_settings()
    assert settings.llm_provider == "gemini"
    assert settings.google_api_key.get_secret_value() == "key"
    assert settings.gemini_embedding_dimensions == 1536
