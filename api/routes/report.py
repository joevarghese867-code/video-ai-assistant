"""
api/routes/report.py

GET /report/{video_id}
Returns the structured video report once the pipeline is complete.
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional, List

from api.pipeline_runner import get_status, get_state

router = APIRouter()


# ---------------------------------------------------------------------------
# Response models
# ---------------------------------------------------------------------------

class VideoInfo(BaseModel):
    duration:         str
    duration_seconds: Optional[float]
    resolution:       Optional[str]
    language:         str
    tone:             str


class Chapter(BaseModel):
    title:      str
    start_time: str
    end_time:   str
    summary:    str


class KeyMoment(BaseModel):
    timestamp:   str
    title:       str
    description: str


class ReportResponse(BaseModel):
    video_id:    str
    title:       str
    video_info:  VideoInfo
    summary:     str
    topics:      List[str]
    chapters:    List[Chapter]
    key_moments: List[KeyMoment]
    keywords:    List[str]


# ---------------------------------------------------------------------------
# Route
# ---------------------------------------------------------------------------

@router.get("/report/{video_id}", response_model=ReportResponse)
async def get_report(video_id: str):
    """
    Returns the full video report.
    Only available once pipeline status is 'completed'.
    """
    status = get_status(video_id)

    if not status:
        raise HTTPException(
            status_code=404,
            detail=f"No pipeline found for video_id '{video_id}'."
        )

    if status["status"] == "running":
        raise HTTPException(
            status_code=202,
            detail=f"Pipeline still running. Current step: {status['step']} ({status['progress']}%)"
        )

    if status["status"] == "failed":
        raise HTTPException(
            status_code=500,
            detail=f"Pipeline failed: {status['error']}"
        )

    state = get_state(video_id)
    if not state or not state.get("report"):
        raise HTTPException(
            status_code=404,
            detail="Report not found in state."
        )

    report = state["report"]

    return ReportResponse(
        video_id=video_id,
        title=report["title"],
        video_info=VideoInfo(**report["video_info"]),
        summary=report["summary"],
        topics=report["topics"],
        chapters=[Chapter(**ch) for ch in report["chapters"]],
        key_moments=[KeyMoment(**km) for km in report["key_moments"]],
        keywords=report["keywords"],
    )