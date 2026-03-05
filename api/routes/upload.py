"""
api/routes/upload.py

POST /upload
Accepts a YouTube URL or a video file upload.
Starts the pipeline in the background and returns a video_id.
"""

import shutil
from pathlib import Path

from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from pydantic import BaseModel
from typing import Optional

from api.pipeline_runner import make_video_id, start_pipeline, get_status

router = APIRouter()

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)


class UploadResponse(BaseModel):
    video_id:  str
    message:   str
    source:    str


@router.post("/upload", response_model=UploadResponse)
async def upload_video(
    url:  Optional[str]        = Form(None),
    file: Optional[UploadFile] = File(None),
):
    """
    Upload a video for processing.

    - Provide `url` for a YouTube link
    - Provide `file` for a local video upload

    Returns a `video_id` to track progress via GET /status/{video_id}
    """
    if not url and not file:
        raise HTTPException(status_code=400, detail="Provide either a YouTube URL or a file.")

    if url and file:
        raise HTTPException(status_code=400, detail="Provide either a URL or a file, not both.")

    # ── YouTube URL ────────────────────────────────────────────────────────
    if url:
        url = url.strip()
        video_id = make_video_id(url.split("v=")[-1].split("&")[0].split("/")[-1])
        video_id = f"yt_{video_id}"

        existing = get_status(video_id)
        if existing and existing["status"] in ("running", "completed"):
            return UploadResponse(
                video_id=video_id,
                message=f"Pipeline already {existing['status']} for this video.",
                source=url,
            )

        start_pipeline(video_id, url)
        return UploadResponse(
            video_id=video_id,
            message="Pipeline started. Poll GET /status/{video_id} for progress.",
            source=url,
        )

    # ── File upload ────────────────────────────────────────────────────────
    SUPPORTED = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".flv", ".wmv"}
    suffix = Path(file.filename).suffix.lower()
    if suffix not in SUPPORTED:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{suffix}'. Supported: {', '.join(SUPPORTED)}"
        )

    # Save uploaded file to data/
    dest = DATA_DIR / file.filename
    counter = 1
    while dest.exists():
        dest = DATA_DIR / f"{Path(file.filename).stem}_{counter}{suffix}"
        counter += 1

    with open(dest, "wb") as f_out:
        shutil.copyfileobj(file.file, f_out)

    video_id = make_video_id(dest.name)

    start_pipeline(video_id, str(dest))

    return UploadResponse(
        video_id=video_id,
        message="File uploaded. Pipeline started. Poll GET /status/{video_id} for progress.",
        source=str(dest),
    )