"""
nodes/combination.py

LangGraph Node: Content Combination & Alignment
Merges transcript, frame analyses, OCR results, and video metadata
into a unified time-aligned timeline, then sends to Gemini 2.5 Flash
via LangChain to produce a structured analysis of the video.
Saves combined_analysis.json to processed_dir.
"""

import json
import os
from pathlib import Path

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage

from state import VideoState


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

MODEL = "gemini-2.5-flash"

SYSTEM_PROMPT = """You are an expert video analyst. You will be given a 
time-aligned transcript of a video that includes:
- VIDEO METADATA: technical details about the video
- SPEECH: what was said at each timestamp
- VISUAL: what was visually happening in the scene
- ON_SCREEN_TEXT: any text that appeared on screen

Analyze this and return ONLY a valid JSON object with no markdown, 
no backticks, and no extra text. Just the raw JSON."""

ANALYSIS_PROMPT = """Here is the complete content of the video:

{timeline}

Based on this, return a JSON object with exactly these fields:

{{
  "summary": "3-5 sentence overview of what this video is about",
  "topics": ["topic1", "topic2", ...],
  "tone": "overall tone/mood of the video",
  "key_moments": [
    {{
      "timestamp": "HH:MM:SS",
      "title": "short title",
      "description": "what makes this moment significant"
    }}
  ],
  "chapters": [
    {{
      "title": "chapter title",
      "start_time": "HH:MM:SS",
      "end_time": "HH:MM:SS",
      "summary": "what happens in this chapter"
    }}
  ],
  "keywords": ["keyword1", "keyword2", ...]
}}"""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_gemini_model() -> ChatGoogleGenerativeAI:
    """Initialize Gemini model via LangChain."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not set in .env file")
    return ChatGoogleGenerativeAI(
        model=MODEL,
        google_api_key=api_key,
        temperature=0,
    )


def _build_timeline(
    transcript: list,
    frame_analyses: list,
    ocr_results: list,
) -> list:
    """
    Merge transcript segments, frame analyses, and OCR results
    into a unified list of timeline entries sorted by timestamp.
    """
    timeline = []

    # Add transcript segments as base entries
    for seg in (transcript or []):
        timeline.append({
            "timestamp_seconds": seg["start"],
            "timestamp": seg["start_timecode"],
            "speech": seg["text"],
            "visual": None,
            "on_screen_text": None,
        })

    # Enrich each entry with visual description from frame analyses
    for entry in timeline:
        t = entry["timestamp_seconds"]
        for analysis in (frame_analyses or []):
            if analysis["start_time_seconds"] <= t <= analysis["end_time_seconds"]:
                entry["visual"] = analysis["description"]
                break

    # Enrich each entry with OCR text visible at that timestamp
    for entry in timeline:
        t = entry["timestamp_seconds"]
        texts = []
        for ocr in (ocr_results or []):
            first = ocr.get("first_seen_seconds", 0)
            last = ocr.get("last_seen_seconds", first + 1)
            if first <= t <= last:
                texts.append(ocr["text"])
        if texts:
            entry["on_screen_text"] = " | ".join(texts)

    timeline.sort(key=lambda x: x["timestamp_seconds"])
    return timeline


def _format_timeline_for_prompt(
    timeline: list,
    video_metadata: dict = None,
) -> str:
    """Format metadata + timeline as readable text for the Gemini prompt."""
    lines = []

    # Include video metadata at the top for better context
    if video_metadata:
        lines.append("VIDEO METADATA:")
        lines.append(f"  Duration   : {video_metadata.get('duration_seconds')}s "
                     f"({round(video_metadata.get('duration_seconds', 0) / 60, 1)} min)")
        lines.append(f"  Resolution : {video_metadata.get('resolution')}")
        lines.append(f"  FPS        : {video_metadata.get('fps')}")
        lines.append(f"  Total Frames: {video_metadata.get('total_frames')}")
        lines.append("")

    lines.append("TIME-ALIGNED CONTENT:")
    lines.append("")

    for entry in timeline:
        lines.append(f"[{entry['timestamp']}]")
        if entry.get("speech"):
            lines.append(f"  SPEECH         : {entry['speech']}")
        if entry.get("visual"):
            lines.append(f"  VISUAL         : {entry['visual']}")
        if entry.get("on_screen_text"):
            lines.append(f"  ON_SCREEN_TEXT : {entry['on_screen_text']}")
        lines.append("")

    return "\n".join(lines)


def _parse_json_response(text: str) -> dict:
    """Safely parse JSON from model response, stripping any accidental markdown."""
    text = text.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        text = "\n".join(lines[1:-1])
    return json.loads(text)


# ---------------------------------------------------------------------------
# Node
# ---------------------------------------------------------------------------

def combination_node(state: VideoState) -> VideoState:
    """
    LangGraph node — combines all extracted data into a unified analysis.

    Inputs from state:  transcript, frame_analyses, ocr_results,
                        video_metadata, processed_dir
    Outputs to state:   combined_analysis, combined_analysis_path
    """
    transcript = state.get("transcript")
    frame_analyses = state.get("frame_analyses")
    ocr_results = state.get("ocr_results")
    video_metadata = state.get("video_metadata")
    processed_dir = state.get("processed_dir")

    if not transcript:
        return {**state, "combination_error": "No transcript found in state"}
    if not processed_dir:
        return {**state, "combination_error": "No processed_dir found in state"}

    print(f"[combination] Building unified timeline...")

    try:
        # Build and format the timeline
        timeline = _build_timeline(transcript, frame_analyses, ocr_results)
        formatted = _format_timeline_for_prompt(timeline, video_metadata)

        print(f"[combination] Timeline has {len(timeline)} entries")
        if video_metadata:
            print(f"[combination] Video: {video_metadata.get('duration_seconds')}s "
                  f"@ {video_metadata.get('resolution')} {video_metadata.get('fps')}fps")
        print(f"[combination] Sending to {MODEL} for analysis...")

        # Send to Gemini
        model = _load_gemini_model()
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=ANALYSIS_PROMPT.format(timeline=formatted)),
        ]
        response = model.invoke(messages)
        raw = response.content.strip()

        # Parse response
        analysis = _parse_json_response(raw)

        # Attach the raw timeline and metadata to the output
        analysis["timeline"] = timeline
        analysis["video_metadata"] = video_metadata

        # Save combined_analysis.json
        output_path = Path(processed_dir) / "combined_analysis.json"
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(analysis, f, indent=2, ensure_ascii=False)

        print(f"[combination] ✅ Analysis complete")
        print(f"[combination] Saved: {output_path}")

        return {
            **state,
            "combined_analysis": analysis,
            "combined_analysis_path": str(output_path),
            "combination_error": None,
        }

    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {exc}"
        print(f"[combination] ❌ Error: {error_msg}")
        return {
            **state,
            "combined_analysis": None,
            "combined_analysis_path": None,
            "combination_error": error_msg,
        }