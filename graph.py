"""
graph.py — Final LangGraph Pipeline

Usage:
    python graph.py <youtube_url>
    python graph.py <path/to/local/video.mp4>

Pipeline:
    ingest_video (pre-graph utility)
        ↓
    video_processing_node
        ↓
    transcription_node
        ↓
    frame_analysis_node
        ↓
    ocr_node
        ↓
    combination_node
        ↓
    report_node
        ↓
    qa_node
"""

import sys
from dotenv import load_dotenv

load_dotenv()

from langgraph.graph import StateGraph, END

from state import VideoState
from utils.video_ingestion import ingest_video
from nodes.video_processing import video_processing_node
from nodes.transcription import transcription_node
from nodes.frame_analysis import frame_analysis_node
from nodes.ocr import ocr_node
from nodes.combination import combination_node
from nodes.report import report_node
from nodes.qa import qa_node


# ---------------------------------------------------------------------------
# Build graph
# ---------------------------------------------------------------------------

def build_graph():
    graph = StateGraph(VideoState)

    # ── Register nodes ─────────────────────────────────────────────────────
    graph.add_node("video_processing", video_processing_node)
    graph.add_node("transcription",    transcription_node)
    graph.add_node("frame_analysis",   frame_analysis_node)
    graph.add_node("ocr",              ocr_node)
    graph.add_node("combination",      combination_node)
    graph.add_node("report",           report_node)
    graph.add_node("qa",               qa_node)

    # ── Wire edges ─────────────────────────────────────────────────────────
    graph.set_entry_point("video_processing")
    graph.add_edge("video_processing", "transcription")
    graph.add_edge("transcription",    "frame_analysis")
    graph.add_edge("frame_analysis",   "ocr")
    graph.add_edge("ocr",              "combination")
    graph.add_edge("combination",      "report")
    graph.add_edge("report",           "qa")
    graph.add_edge("qa",               END)

    return graph.compile()


# ---------------------------------------------------------------------------
# Initial state
# ---------------------------------------------------------------------------

def build_initial_state(video_info: dict) -> VideoState:
    """Build a fully initialized state from video ingestion output."""
    return {
        # ── Ingestion ──────────────────────────────────────────────────────
        "video_path":             video_info["video_path"],
        "video_filename":         video_info["video_filename"],
        "metadata":               video_info["metadata"],

        # ── Video Processing ───────────────────────────────────────────────
        "processed_dir":          None,
        "audio_path":             None,
        "frames_dir":             None,
        "scenes":                 None,
        "video_metadata":         None,
        "processing_error":       None,

        # ── Transcription ──────────────────────────────────────────────────
        "transcript":             None,
        "transcript_path":        None,
        "full_text":              None,
        "transcript_language":    None,
        "transcription_error":    None,

        # ── Frame Analysis ─────────────────────────────────────────────────
        "frame_analyses":         None,
        "frame_analyses_path":    None,
        "frame_analysis_error":   None,

        # ── OCR ────────────────────────────────────────────────────────────
        "ocr_results":            None,
        "ocr_results_path":       None,
        "ocr_error":              None,

        # ── Combination ────────────────────────────────────────────────────
        "combined_analysis":      None,
        "combined_analysis_path": None,
        "combination_error":      None,

        # ── Report ─────────────────────────────────────────────────────────
        "report":                 None,
        "report_path":            None,
        "report_txt_path":        None,
        "report_error":           None,

        # ── Q&A ────────────────────────────────────────────────────────────
        "qa_history":             None,
        "qa_error":               None,
    }


# ---------------------------------------------------------------------------
# Error check helper
# ---------------------------------------------------------------------------

def _check_errors(state: VideoState):
    """Print any node errors found in state."""
    error_fields = [
        ("video_processing", "processing_error"),
        ("transcription",    "transcription_error"),
        ("frame_analysis",   "frame_analysis_error"),
        ("ocr",              "ocr_error"),
        ("combination",      "combination_error"),
        ("report",           "report_error"),
        ("qa",               "qa_error"),
    ]
    for node_name, field in error_fields:
        error = state.get(field)
        if error:
            print(f"[{node_name}] ⚠️  Error: {error}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    source = sys.argv[1] if len(sys.argv) > 1 else ""

    if not source:
        print("Usage:")
        print("  python graph.py <youtube_url>")
        print("  python graph.py <path/to/local/video.mp4>")
        sys.exit(1)

    print("═" * 60)
    print("🎬  VIDEO AI ASSISTANT")
    print("═" * 60)

    # ── Step 1: Ingest (pre-graph) ─────────────────────────────────────────
    print("\n[1/7] Ingesting video...")
    video_info = ingest_video(source)

    # ── Step 2: Run pipeline ───────────────────────────────────────────────
    print("\n[2/7] Processing video (audio, frames, scenes)...")
    print("[3/7] Transcribing audio...")
    print("[4/7] Analysing frames with Gemini...")
    print("[5/7] Extracting on-screen text (OCR)...")
    print("[6/7] Combining all data...")
    print("[7/7] Generating report...\n")

    app           = build_graph()
    initial_state = build_initial_state(video_info)
    final_state   = app.invoke(initial_state)

    # ── Check for errors ───────────────────────────────────────────────────
    _check_errors(final_state)