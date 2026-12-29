from collections.abc import Iterator
from contextlib import contextmanager

import psycopg

from app.llm.errors import NETWORK_ERRORS, is_temporary


class TemporaryModelError(Exception):
    pass


RETRY_ON = (*NETWORK_ERRORS, psycopg.OperationalError, TemporaryModelError)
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
        if is_temporary(error):
            raise TemporaryModelError(str(error)) from error
        raise
