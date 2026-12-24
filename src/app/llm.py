from typing import assert_never

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_ollama import ChatOllama, OllamaEmbeddings
from pydantic import SecretStr

from app.config import Provider, Settings

# 0 turns thinking off, -1 lets the model decide, None keeps the model's default.
GEMINI_THINKING_BUDGET = {False: 0, True: -1, None: None}


def get_chat_model(settings: Settings, provider: Provider, model: str) -> BaseChatModel:
    return build_chat_model(
        provider=provider,
        model=model,
        timeout=settings.llm_timeout,
        google_api_key=settings.google_api_key,
        ollama_base_url=settings.ollama_base_url,
        ollama_num_ctx=settings.ollama_num_ctx,
    )


def build_chat_model(
    *,
    provider: Provider,
    model: str,
    timeout: float,
    google_api_key: SecretStr | None,
    ollama_base_url: str,
    ollama_num_ctx: int,
    thinking: bool | None = None,
) -> BaseChatModel:
    match provider:
        case "gemini":
            return ChatGoogleGenerativeAI(
                model=model,
                google_api_key=google_api_key,
                timeout=timeout,
                thinking_budget=GEMINI_THINKING_BUDGET[thinking],
            )
        case "ollama":
            return ChatOllama(
                model=model,
                base_url=ollama_base_url,
                client_kwargs={"timeout": timeout},
                num_ctx=ollama_num_ctx,
                reasoning=thinking,
            )
        case _:
            assert_never(provider)


def get_embeddings(settings: Settings) -> Embeddings:
    match settings.llm_provider:
        case "gemini":
            return GoogleGenerativeAIEmbeddings(
                model=settings.embedding_model,
                google_api_key=settings.google_api_key,
                output_dimensionality=settings.gemini_embedding_dimensions,
            )
        case "ollama":
            return OllamaEmbeddings(
                model=settings.embedding_model,
                base_url=settings.ollama_base_url,
                client_kwargs={"timeout": settings.llm_timeout},
            )
        case _:
            assert_never(settings.llm_provider)
