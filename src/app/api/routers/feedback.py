import asyncio
import uuid
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel

from app.api.dependencies import get_db_settings
from app.db.config import DatabaseSettings
from app.monitoring.db.save import AnswerNotFoundError, save_feedback

ANSWER_NOT_FOUND = "Ответ не найден."

router = APIRouter()


class FeedbackRequest(BaseModel):
    answer_id: uuid.UUID
    feedback: Literal[-1, 1]


@router.post("/feedback", status_code=status.HTTP_204_NO_CONTENT)
async def feedback(
    body: FeedbackRequest,
    db_settings: Annotated[DatabaseSettings, Depends(get_db_settings)],
) -> None:
    try:
        await asyncio.to_thread(
            save_feedback, db_settings, body.answer_id, body.feedback
        )
    except AnswerNotFoundError as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=ANSWER_NOT_FOUND
        ) from error
