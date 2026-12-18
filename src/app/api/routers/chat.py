import uuid
from typing import Annotated

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from app.api.dependencies import get_chat_service
from app.chat_service import ChatService
from app.search.sources import Source

router = APIRouter()


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    thread_id: str = Field(
        default_factory=lambda: uuid.uuid4().hex, min_length=1, max_length=100
    )


class ChatAnswer(BaseModel):
    answer_id: uuid.UUID
    thread_id: str
    question: str
    answer: str
    sources: list[Source]
    unsupported_citations: list[str]


@router.post("/chat")
async def chat(
    body: ChatRequest,
    service: Annotated[ChatService, Depends(get_chat_service)],
) -> ChatAnswer:
    reply = await service.answer(body.question, body.thread_id)

    return ChatAnswer(
        answer_id=reply.answer_id,
        thread_id=body.thread_id,
        question=body.question,
        answer=reply.cited.text,
        sources=reply.cited.sources,
        unsupported_citations=reply.cited.unsupported,
    )
