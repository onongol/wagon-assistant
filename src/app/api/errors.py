from fastapi import Request, status
from fastapi.responses import JSONResponse

from app.agent import (
    AgentError,
    AgentFailed,
    AgentTimeout,
    ModelUnavailable,
    StepLimitExceeded,
)

AGENT_ERROR_STATUS: dict[type[AgentError], int] = {
    AgentTimeout: status.HTTP_504_GATEWAY_TIMEOUT,
    ModelUnavailable: status.HTTP_503_SERVICE_UNAVAILABLE,
    StepLimitExceeded: status.HTTP_500_INTERNAL_SERVER_ERROR,
    AgentFailed: status.HTTP_500_INTERNAL_SERVER_ERROR,
}


async def agent_error(request: Request, error: AgentError) -> JSONResponse:
    return JSONResponse(
        status_code=AGENT_ERROR_STATUS[type(error)], content={"detail": error.message}
    )
