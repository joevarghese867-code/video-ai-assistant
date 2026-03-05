"""
nodes/frame_analysis.py

LangGraph Node: Frame Analysis (Visual Understanding)
Takes 1 representative frame per scene, sends to Gemini 2.5 Flash
via langchain_google_genai, and gets a description of what's visually
happening at that moment. Saves frame_analyses.json to processed_dir.
"""

import base64
import json
import time
from pathlib import Path

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage

from state import VideoState


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

MODEL = "gemini-2.5-flash"

REQUESTS_PER_MINUTE = 8
DELAY_BETWEEN_REQUESTS = 60 / REQUESTS_PER_MINUTE   # 7.5 seconds
MAX_RETRIES = 3
MIN_SCENE_DURATION = 3.0

PROMPT = """Analyze this video frame and describe:
1. What is visually happening in the scene
2. Any text visible on screen
3. The mood or tone of the scene
4. Any notable visual elements (people, objects, setting)

Be concise but specific. 2-4 sentences max."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_gemini_model() -> ChatGoogleGenerativeAI:
    """Initialize Gemini model via LangChain."""
    import os
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not set in .env file")
    return ChatGoogleGenerativeAI(
        model=MODEL,
        google_api_key=api_key,
        temperature=0,
    )


def _get_scene_representative_frames(scenes: list, frames_dir: str) -> list:
    """
    For each scene, find the frame image closest to the scene's midpoint timestamp.
    Returns list of (scene_dict, frame_path) tuples.
    """
    frames_path = Path(frames_dir)
    all_frames = sorted(frames_path.glob("*.png"))

    if not all_frames:
        raise RuntimeError(f"No frames found in {frames_dir}")

    second_to_frame = {}
    for frame in all_frames:
        parts = frame.stem.split("_")
        if len(parts) >= 3:
            timecode = parts[2]
            try:
                minutes = int(timecode[:2])
                secs = int(timecode[3:5])
                second = minutes * 60 + secs
                second_to_frame[second] = frame
            except (ValueError, IndexError):
                continue

    if not second_to_frame:
        raise RuntimeError("Could not parse frame timestamps from filenames")

    sorted_seconds = sorted(second_to_frame.keys())

    def closest_frame(target_second: float) -> Path:
        closest = min(sorted_seconds, key=lambda s: abs(s - target_second))
        return second_to_frame[closest]

    result = []
    for scene in scenes:
        mid_time = (scene["start_time_seconds"] + scene["end_time_seconds"]) / 2
        frame_path = closest_frame(mid_time)
        result.append((scene, frame_path))

    return result


def _image_to_base64(image_path: Path) -> str:
    """Read image file and return base64 encoded string."""
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def _analyze_frame(model: ChatGoogleGenerativeAI, image_path: Path, retries: int = MAX_RETRIES) -> str:
    """Send a single frame to Gemini 2.5 Flash with retry on rate limit."""
    image_data = _image_to_base64(image_path)

    for attempt in range(retries):
        try:
            message = HumanMessage(content=[
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{image_data}"},
                },
                {
                    "type": "text",
                    "text": PROMPT,
                },
            ])
            response = model.invoke([message])
            return response.content.strip()

        except Exception as e:
            error_str = str(e).lower()
            if "429" in error_str or "rate" in error_str or "quota" in error_str:
                wait = 60 * (attempt + 1)
                print(f"[frame_analysis] Rate limit hit — waiting {wait}s before retry {attempt + 1}/{retries}...")
                time.sleep(wait)
            else:
                raise

    raise RuntimeError(f"Failed after {retries} retries due to rate limiting")


# ---------------------------------------------------------------------------
# Node
# ---------------------------------------------------------------------------

def frame_analysis_node(state: VideoState) -> VideoState:
    """
    LangGraph node — analyses one representative frame per scene using Gemini.

    Inputs from state:  scenes, frames_dir, processed_dir
    Outputs to state:   frame_analyses, frame_analyses_path
    """
    scenes = state.get("scenes")
    frames_dir = state.get("frames_dir")
    processed_dir = state.get("processed_dir")

    if not scenes:
        return {**state, "frame_analysis_error": "No scenes found in state"}
    if not frames_dir or not Path(frames_dir).exists():
        return {**state, "frame_analysis_error": f"Frames dir not found: {frames_dir}"}

    print(f"[frame_analysis] Analysing {len(scenes)} scenes with {MODEL}...")

    try:
        model = _load_gemini_model()

        scene_frames = _get_scene_representative_frames(scenes, frames_dir)

        before = len(scene_frames)
        scene_frames = [
            (scene, frame) for scene, frame in scene_frames
            if scene["end_time_seconds"] - scene["start_time_seconds"] >= MIN_SCENE_DURATION
        ]
        print(f"[frame_analysis] Filtered {before - len(scene_frames)} short scenes, {len(scene_frames)} remaining")

        frame_analyses = []
        for i, (scene, frame_path) in enumerate(scene_frames):
            print(f"[frame_analysis] Scene {i + 1}/{len(scene_frames)}: {frame_path.name}")

            description = _analyze_frame(model, frame_path)

            frame_analyses.append({
                "scene_index": scene["scene_index"],
                "start_time_seconds": scene["start_time_seconds"],
                "end_time_seconds": scene["end_time_seconds"],
                "start_timecode": scene["start_timecode"],
                "end_timecode": scene["end_timecode"],
                "representative_frame": frame_path.name,
                "description": description,
            })

            if i < len(scene_frames) - 1:
                print(f"[frame_analysis] Waiting {DELAY_BETWEEN_REQUESTS:.1f}s (rate limit)...")
                time.sleep(DELAY_BETWEEN_REQUESTS)

        # Save — overwrites previous run if exists
        output_path = Path(processed_dir) / "frame_analyses.json"
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(frame_analyses, f, indent=2, ensure_ascii=False)

        print(f"[frame_analysis] ✅ {len(frame_analyses)} scenes analysed")
        print(f"[frame_analysis] Saved: {output_path}")

        return {
            **state,
            "frame_analyses": frame_analyses,
            "frame_analyses_path": str(output_path),
            "frame_analysis_error": None,
        }

    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {exc}"
        print(f"[frame_analysis] ❌ Error: {error_msg}")
        return {
            **state,
            "frame_analyses": None,
            "frame_analyses_path": None,
            "frame_analysis_error": error_msg,
        }