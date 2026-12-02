from typing import assert_never

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_ollama import ChatOllama, OllamaEmbeddings

from app.config import Settings


def get_chat_model(settings: Settings) -> BaseChatModel:
    match settings.llm_provider:
        case "gemini":
            return ChatGoogleGenerativeAI(
                model=settings.llm_model,
                google_api_key=settings.google_api_key,
                timeout=settings.llm_timeout,
            )
        case "ollama":
            return ChatOllama(
                model=settings.llm_model,
                base_url=settings.ollama_base_url,
                client_kwargs={"timeout": settings.llm_timeout},
                num_ctx=settings.ollama_num_ctx,
            )
        case _:
            assert_never(settings.llm_provider)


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
