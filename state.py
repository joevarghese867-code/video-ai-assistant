"""
state.py — Single source of truth for the LangGraph pipeline state.
All nodes import VideoState from here.
"""

from typing import TypedDict, Optional, List


class VideoState(TypedDict):

    # ── Ingestion (utils/video_ingestion.py) ──────────────────────────────
    video_path: str
    video_filename: str
    metadata: dict

    # ── Video Processing Node ──────────────────────────────────────────────
    processed_dir: Optional[str]
    audio_path: Optional[str]
    frames_dir: Optional[str]
    scenes: Optional[List[dict]]
    video_metadata: Optional[dict]
    processing_error: Optional[str]

    # ── Transcription Node ─────────────────────────────────────────────────
    transcript: Optional[List[dict]]
    transcript_path: Optional[str]
    full_text: Optional[str]
    transcript_language: Optional[str]
    transcription_error: Optional[str]

    # ── Frame Analysis Node ────────────────────────────────────────────────
    frame_analyses: Optional[List[dict]]
    frame_analyses_path: Optional[str]
    frame_analysis_error: Optional[str]

    # ── OCR Node ──────────────────────────────────────────────────────────
    ocr_results: Optional[List[dict]]
    ocr_results_path: Optional[str]
    ocr_error: Optional[str]

    # ── Combination Node ───────────────────────────────────────────────────
    combined_analysis: Optional[dict]
    combined_analysis_path: Optional[str]
    combination_error: Optional[str]

    # ── QA Node (coming soon) ──────────────────────────────────────────────
    # qa_answer: Optional[str]
    # qa_error: Optional[str]

    # ── Report Node ────────────────────────────────────────────────────────
    report: Optional[dict]
    report_path: Optional[str]
    report_txt_path: Optional[str]
    report_error: Optional[str]

    # ── Q&A Node ───────────────────────────────────────────────────────────
    qa_history: Optional[List[dict]]
    qa_error: Optional[str]