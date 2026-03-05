"""
api/routes/status.py

GET /status/{video_id}
Returns the current pipeline status for a given video_id.
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional

from api.pipeline_runner import get_status

router = APIRouter()


class StatusResponse(BaseModel):
    video_id:   str
    status:     str        # queued | running | completed | failed
    step:       str
    progress:   int        # 0-100
    error:      Optional[str]
    updated_at: str


@router.get("/status/{video_id}", response_model=StatusResponse)
async def get_pipeline_status(video_id: str):
    """
    Poll this endpoint to track pipeline progress.

    Status values:
    - queued     → pipeline is waiting to start
    - running    → pipeline is actively processing
    - completed  → pipeline finished, report is ready
    - failed     → pipeline encountered an error
    """
    status = get_status(video_id)

    if not status:
        raise HTTPException(
            status_code=404,
            detail=f"No pipeline found for video_id '{video_id}'. Upload a video first."
        )

    return StatusResponse(**status)