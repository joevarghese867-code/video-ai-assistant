"""
tests/test_combination.py

Run: python -m tests.test_combination

Loads all already-processed outputs and runs only the combination node.
"""

import json
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

from nodes.combination import combination_node

PROCESSED_DIR = "data/processed/NO EXCUSES - Best Motivational Video"


def load_json(filename):
    path = Path(PROCESSED_DIR) / filename
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    print(f"Warning: {filename} not found, using None")
    return None


# Load all previously processed outputs
transcript_data = load_json("transcript.json")
transcript      = transcript_data.get("segments") if transcript_data else None
frame_analyses  = load_json("frame_analyses.json")
ocr_data        = load_json("ocr_results.json")
video_metadata  = load_json("metadata.json")

print(f"Loaded transcript    : {len(transcript) if transcript else 0} segments")
print(f"Loaded frame_analyses: {len(frame_analyses) if frame_analyses else 0} scenes")
print(f"Loaded ocr_results   : {len(ocr_data) if ocr_data else 0} entries")
print(f"Loaded video_metadata: {video_metadata}")

state = {
    "video_path":             "data/NO EXCUSES - Best Motivational Video.mp4",
    "video_filename":         "NO EXCUSES - Best Motivational Video.mp4",
    "metadata":               {},
    "processed_dir":          PROCESSED_DIR,
    "audio_path":             f"{PROCESSED_DIR}/audio.wav",
    "frames_dir":             f"{PROCESSED_DIR}/frames",
    "scenes":                 None,
    "video_metadata":         video_metadata,
    "processing_error":       None,
    "transcript":             transcript,
    "transcript_path":        f"{PROCESSED_DIR}/transcript.json",
    "full_text":              None,
    "transcript_language":    "en",
    "transcription_error":    None,
    "frame_analyses":         frame_analyses,
    "frame_analyses_path":    f"{PROCESSED_DIR}/frame_analyses.json",
    "frame_analysis_error":   None,
    "ocr_results":            ocr_data,
    "ocr_results_path":       f"{PROCESSED_DIR}/ocr_results.json",
    "ocr_error":              None,
    "combined_analysis":      None,
    "combined_analysis_path": None,
    "combination_error":      None,
}

result = combination_node(state)

print("\n── Combination Results ───────────────────────────────")
print(f"  output path : {result['combined_analysis_path']}")
print(f"  error       : {result['combination_error']}")

if result["combined_analysis"]:
    analysis = result["combined_analysis"]
    print(f"\n── Summary ───────────────────────────────────────────")
    print(f"  {analysis.get('summary')}")
    print(f"\n── Tone ──────────────────────────────────────────────")
    print(f"  {analysis.get('tone')}")
    print(f"\n── Topics ────────────────────────────────────────────")
    for topic in analysis.get("topics", []):
        print(f"  - {topic}")
    print(f"\n── Keywords ──────────────────────────────────────────")
    print(f"  {', '.join(analysis.get('keywords', []))}")
    print(f"\n── Chapters ({len(analysis.get('chapters', []))}) ────────────────────────────────")
    for ch in analysis.get("chapters", []):
        print(f"  [{ch['start_time']} → {ch['end_time']}] {ch['title']}")
        print(f"    {ch['summary']}")
    print(f"\n── Key Moments ({len(analysis.get('key_moments', []))}) ─────────────────────────")
    for km in analysis.get("key_moments", []):
        print(f"  [{km['timestamp']}] {km['title']}")
        print(f"    {km['description']}")