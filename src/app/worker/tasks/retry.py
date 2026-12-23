import httpx
import psycopg

RETRY_ON = (
    ConnectionError,
    httpx.ConnectError,
    httpx.TimeoutException,
    psycopg.OperationalError,
)
BACKOFF = {
    "retry_backoff": 60,
    "retry_backoff_max": 600,
    "retry_jitter": True,
    "max_retries": 8,
}
