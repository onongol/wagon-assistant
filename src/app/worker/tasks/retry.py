from collections.abc import Iterator
from contextlib import contextmanager

import httpx
import psycopg
from google.genai.errors import APIError
from ollama import ResponseError


class TemporaryModelError(Exception):
    pass


NETWORK_ERRORS = (ConnectionError, httpx.ConnectError, httpx.TimeoutException)
RETRY_ON = (*NETWORK_ERRORS, psycopg.OperationalError, TemporaryModelError)
TEMPORARY_STATUSES = {408, 429, 500, 502, 503, 504}
BACKOFF = {
    "retry_backoff": 60,
    "retry_backoff_max": 600,
    "retry_jitter": True,
    "max_retries": 8,
}


@contextmanager
def temporary_model_errors() -> Iterator[None]:
    """Raise `TemporaryModelError` for provider errors that may pass on their own."""
    try:
        yield
    except RETRY_ON:
        raise
    except Exception as error:
        if _is_temporary(error) or _is_temporary(error.__cause__):
            raise TemporaryModelError(str(error)) from error
        raise


def _is_temporary(error: BaseException | None) -> bool:
    match error:
        case ResponseError():
            return error.status_code in TEMPORARY_STATUSES
        case APIError():
            return error.code in TEMPORARY_STATUSES
        case _:
            return isinstance(error, NETWORK_ERRORS)
