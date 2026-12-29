import httpx
from google.genai.errors import APIError
from ollama import ResponseError

NETWORK_ERRORS = (
    ConnectionError,
    httpx.NetworkError,
    httpx.RemoteProtocolError,
    httpx.TimeoutException,
)
TEMPORARY_STATUSES = {408, 429, 500, 502, 503, 504}


def is_temporary(error: BaseException) -> bool:
    """Tell whether a model call failed for a reason that may pass on its own."""
    return _is_temporary(error) or _is_temporary(error.__cause__)


def _is_temporary(error: BaseException | None) -> bool:
    match error:
        case ResponseError():
            return error.status_code in TEMPORARY_STATUSES
        case APIError():
            return error.code in TEMPORARY_STATUSES
        case _:
            return isinstance(error, NETWORK_ERRORS)
