import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.agent import AgentError, open_agent
from app.api.dependencies import State
from app.api.errors import agent_error
from app.api.routers import chat, feedback, page
from app.db.config import get_database_settings
from app.llm.config import get_settings, model_name
from app.llm.models import get_chat_model
from app.monitoring.db.create_table import create_table
from app.tracing.client import get_langfuse
from app.tracing.config import get_langfuse_settings


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[State]:
    settings = get_settings()
    db_settings = get_database_settings()
    await asyncio.to_thread(create_table, db_settings)
    model = get_chat_model(settings, settings.llm_provider, settings.llm_model)
    tracing = get_langfuse_settings()
    langfuse = get_langfuse(tracing)

    try:
        async with open_agent(model) as agent:
            yield {
                "agent": agent,
                "db_settings": db_settings,
                "model_name": model_name(settings.llm_provider, settings.llm_model),
                "agent_timeout": settings.agent_timeout,
                "langfuse_public_key": (
                    tracing.public_key if langfuse is not None else None
                ),
            }
    finally:
        if langfuse is not None:
            await asyncio.to_thread(langfuse.shutdown)


app = FastAPI(
    title="Wagon assistant",
    lifespan=lifespan,
    exception_handlers={AgentError: agent_error},
)
app.include_router(chat.router)
app.include_router(feedback.router)
app.include_router(page.router)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}
