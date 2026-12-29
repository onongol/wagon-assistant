import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.agent import (
    AgentError,
    AgentFailed,
    AgentTimeout,
    ModelUnavailable,
    StepLimitExceeded,
)
from app.api.errors import AGENT_ERROR_STATUS, agent_error


@pytest.mark.parametrize(
    ("error", "status_code"),
    [
        (StepLimitExceeded, 500),
        (AgentTimeout, 504),
        (ModelUnavailable, 503),
        (AgentFailed, 500),
    ],
)
def test_agent_error_becomes_http_status(error, status_code):
    app = FastAPI(exception_handlers={AgentError: agent_error})

    @app.get("/")
    async def fail():
        raise error

    response = TestClient(app).get("/")

    assert response.status_code == status_code
    assert response.json() == {"detail": error.message}


def test_every_agent_error_has_a_status():
    assert set(AGENT_ERROR_STATUS) == set(AgentError.__subclasses__())
