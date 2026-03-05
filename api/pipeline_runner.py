"""
api/pipeline_runner.py

Manages background pipeline execution, status tracking,
and in-memory state storage per video_id.
"""

import re
import threading
from pathlib import Path
from typing import Optional
from datetime import datetime

from dotenv import load_dotenv
load_dotenv()

from utils.video_ingestion import ingest_video
from nodes.video_processing import video_processing_node
from nodes.transcription import transcription_node
from nodes.frame_analysis import frame_analysis_node
from nodes.ocr import ocr_node
from nodes.combination import combination_node
from nodes.report import report_node
from state import VideoState


# ---------------------------------------------------------------------------
# In-memory store
# ---------------------------------------------------------------------------

# Keyed by video_id
_pipeline_status: dict[str, dict] = {}
_pipeline_state:  dict[str, VideoState] = {}
_chat_history:    dict[str, list] = {}   # video_id → list of LangChain messages


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_video_id(filename: str) -> str:
    """Generate a clean video_id from a filename."""
    stem = Path(filename).stem
    clean = re.sub(r'[^a-zA-Z0-9_\-]', '_', stem)
    clean = re.sub(r'_+', '_', clean).strip('_')
    return clean[:80]


def get_status(video_id: str) -> Optional[dict]:
    return _pipeline_status.get(video_id)


def get_state(video_id: str) -> Optional[VideoState]:
    return _pipeline_state.get(video_id)


def get_chat_history(video_id: str) -> list:
    return _chat_history.get(video_id, [])


def set_chat_history(video_id: str, history: list):
    _chat_history[video_id] = history


def _set_status(video_id: str, step: str, progress: int, status: str = "running", error: str = None):
    _pipeline_status[video_id] = {
        "video_id":  video_id,
        "status":    status,       # running | completed | failed
        "step":      step,
        "progress":  progress,     # 0-100
        "error":     error,
        "updated_at": datetime.utcnow().isoformat(),
    }


# ---------------------------------------------------------------------------
# Pipeline runner
# ---------------------------------------------------------------------------

STEPS = [
    (10,  "ingesting video"),
    (25,  "processing video"),
    (40,  "transcribing audio"),
    (55,  "analysing frames"),
    (70,  "extracting text (OCR)"),
    (85,  "combining analysis"),
    (95,  "generating report"),
]


def _run_pipeline(video_id: str, source: str):
    """
    Run the full pipeline in a background thread.
    Updates _pipeline_status and _pipeline_state as it progresses.
    Note: qa_node is NOT run here — Q&A is handled per-request in the chat route.
    """
    try:
        # Step 1: Ingest
        _set_status(video_id, "ingesting video", 10)
        video_info = ingest_video(source)

        state: VideoState = {
            "video_path":             video_info["video_path"],
            "video_filename":         video_info["video_filename"],
            "metadata":               video_info["metadata"],
            "processed_dir":          None,
            "audio_path":             None,
            "frames_dir":             None,
            "scenes":                 None,
            "video_metadata":         None,
            "processing_error":       None,
            "transcript":             None,
            "transcript_path":        None,
            "full_text":              None,
            "transcript_language":    None,
            "transcription_error":    None,
            "frame_analyses":         None,
            "frame_analyses_path":    None,
            "frame_analysis_error":   None,
            "ocr_results":            None,
            "ocr_results_path":       None,
            "ocr_error":              None,
            "combined_analysis":      None,
            "combined_analysis_path": None,
            "combination_error":      None,
            "report":                 None,
            "report_path":            None,
            "report_txt_path":        None,
            "report_error":           None,
            "qa_history":             None,
            "qa_error":               None,
        }

        # Step 2: Video processing
        _set_status(video_id, "processing video", 25)
        state = video_processing_node(state)
        if state.get("processing_error"):
            raise RuntimeError(state["processing_error"])

        # Step 3: Transcription
        _set_status(video_id, "transcribing audio", 40)
        state = transcription_node(state)
        if state.get("transcription_error"):
            raise RuntimeError(state["transcription_error"])

        # Step 4: Frame analysis
        _set_status(video_id, "analysing frames", 55)
        state = frame_analysis_node(state)
        if state.get("frame_analysis_error"):
            raise RuntimeError(state["frame_analysis_error"])

        # Step 5: OCR
        _set_status(video_id, "extracting text (OCR)", 70)
        state = ocr_node(state)
        if state.get("ocr_error"):
            raise RuntimeError(state["ocr_error"])

        # Step 6: Combination
        _set_status(video_id, "combining analysis", 85)
        state = combination_node(state)
        if state.get("combination_error"):
            raise RuntimeError(state["combination_error"])

        # Step 7: Report
        _set_status(video_id, "generating report", 95)
        state = report_node(state)
        if state.get("report_error"):
            raise RuntimeError(state["report_error"])

        # Done
        _pipeline_state[video_id] = state
        _set_status(video_id, "completed", 100, status="completed")

    except Exception as exc:
        _set_status(
            video_id,
            step="failed",
            progress=0,
            status="failed",
            error=str(exc),
        )


def start_pipeline(video_id: str, source: str):
    """Start the pipeline in a background thread."""
    _set_status(video_id, "queued", 0)
    thread = threading.Thread(
        target=_run_pipeline,
        args=(video_id, source),
        daemon=True,
    )
    thread.start()