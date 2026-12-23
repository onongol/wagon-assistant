import httpx
import psycopg
import pytest
from google.genai.errors import APIError
from langchain_google_genai._common import GoogleGenerativeAIError
from ollama import ResponseError

from app.worker.tasks.retry import TemporaryModelError, temporary_model_errors


def gemini(cause):
    error = GoogleGenerativeAIError("Error embedding content")
    error.__cause__ = cause
    return error


def raised(error):
    with pytest.raises(Exception) as caught, temporary_model_errors():
        raise error
    return caught.value


@pytest.mark.parametrize(
    "error",
    [
        ResponseError("busy", 429),
        ResponseError("model is loading", 503),
        gemini(APIError(429, {})),
        gemini(APIError(500, {})),
        gemini(httpx.ReadTimeout("slow")),
        APIError(503, {}),
    ],
)
def test_temporary_provider_errors_are_converted(error):
    converted = raised(error)
    assert isinstance(converted, TemporaryModelError)
    assert converted.__cause__ is error


@pytest.mark.parametrize(
    "error",
    [
        ResponseError("bad request", 400),
        ResponseError("model not found", 404),
        gemini(APIError(400, {})),
        gemini(APIError(404, {})),
        gemini(None),
        ValueError("No text found"),
        ConnectionError("Failed to connect to Ollama"),
        psycopg.OperationalError("server closed the connection"),
    ],
)
def test_other_errors_pass_unchanged(error):
    assert raised(error) is error
