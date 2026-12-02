import pytest
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_ollama import ChatOllama, OllamaEmbeddings

from app.llm import get_chat_model, get_embeddings


@pytest.fixture
def ollama(make_settings):
    return make_settings(
        llm_timeout=60, ollama_base_url="http://ollama:1234", ollama_num_ctx=8192
    )


@pytest.fixture
def gemini(make_settings):
    return make_settings(
        llm_provider="gemini",
        google_api_key="key",
        llm_timeout=60,
        gemini_embedding_dimensions=1536,
    )


def test_ollama_chat_model(ollama):
    model = get_chat_model(ollama)
    assert isinstance(model, ChatOllama)
    assert model.model == "chat-model"
    assert model.base_url == "http://ollama:1234"
    assert model.num_ctx == 8192
    assert model.client_kwargs == {"timeout": 60}


def test_ollama_embeddings(ollama):
    embeddings = get_embeddings(ollama)
    assert isinstance(embeddings, OllamaEmbeddings)
    assert embeddings.model == "embedding-model"
    assert embeddings.base_url == "http://ollama:1234"
    assert embeddings.client_kwargs == {"timeout": 60}


def test_gemini_chat_model(gemini):
    model = get_chat_model(gemini)
    assert isinstance(model, ChatGoogleGenerativeAI)
    assert model.model.removeprefix("models/") == "chat-model"
    assert model.google_api_key.get_secret_value() == "key"
    assert model.timeout == 60


def test_gemini_embeddings(gemini):
    embeddings = get_embeddings(gemini)
    assert isinstance(embeddings, GoogleGenerativeAIEmbeddings)
    assert embeddings.model.removeprefix("models/") == "embedding-model"
    assert embeddings.google_api_key.get_secret_value() == "key"
    assert embeddings.output_dimensionality == 1536


@pytest.mark.parametrize("factory", [get_chat_model, get_embeddings])
def test_unknown_provider_fails(ollama, factory):
    settings = ollama.model_copy(update={"llm_provider": "openai"})
    with pytest.raises(AssertionError, match="openai"):
        factory(settings)
