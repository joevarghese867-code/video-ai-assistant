"""
tests/test_frame_analysis.py

Run: python -m tests.test_frame_analysis

Assumes video has already been processed — loads scenes.json directly
and runs only the frame analysis node.
"""

import json
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

from nodes.frame_analysis import frame_analysis_node

# ── Point to your already-processed folder ────────────────────────────────
PROCESSED_DIR = "data/processed/NO EXCUSES - Best Motivational Video"

# Load scenes from the already saved scenes.json
scenes_path = Path(PROCESSED_DIR) / "scenes.json"
with open(scenes_path, "r") as f:
    scenes = json.load(f)

print(f"Loaded {len(scenes)} scenes from {scenes_path}")

# ── Build minimal state ────────────────────────────────────────────────────
state = {
    "video_path":            "data/NO EXCUSES - Best Motivational Video.mp4",
    "video_filename":        "NO EXCUSES - Best Motivational Video.mp4",
    "metadata":              {},
    "processed_dir":         PROCESSED_DIR,
    "audio_path":            f"{PROCESSED_DIR}/audio.wav",
    "frames_dir":            f"{PROCESSED_DIR}/frames",
    "scenes":                scenes,
    "video_metadata":        None,
    "processing_error":      None,
    "transcript":            None,
    "transcript_path":       None,
    "full_text":             None,
    "transcript_language":   None,
    "transcription_error":   None,
    "frame_analyses":        None,
    "frame_analyses_path":   None,
    "frame_analysis_error":  None,
}

# ── Run node ───────────────────────────────────────────────────────────────
result = frame_analysis_node(state)

print("\n── Frame Analysis Results ────────────────────────────")
print(f"  scenes analysed : {len(result['frame_analyses']) if result['frame_analyses'] else 0}")
print(f"  output path     : {result['frame_analyses_path']}")
print(f"  error           : {result['frame_analysis_error']}")
print(f"\n── First 3 Scene Descriptions ────────────────────────")
for analysis in (result["frame_analyses"] or [])[:3]:
    print(f"\n  Scene {analysis['scene_index']} [{analysis['start_timecode']} → {analysis['end_timecode']}]")
    print(f"  Frame : {analysis['representative_frame']}")
    print(f"  Desc  : {analysis['description']}")