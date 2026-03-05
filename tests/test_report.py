"""
tests/test_report.py

Run: python -m tests.test_report

Loads combined_analysis.json and runs only the report node.
"""

import json
from pathlib import Path

from nodes.report import report_node

PROCESSED_DIR = "data/processed/NO EXCUSES - Best Motivational Video"


def load_json(filename):
    path = Path(PROCESSED_DIR) / filename
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    print(f"Warning: {filename} not found, using None")
    return None


combined_analysis = load_json("combined_analysis.json")
video_metadata    = load_json("metadata.json")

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
    "transcript":             None,
    "transcript_path":        None,
    "full_text":              None,
    "transcript_language":    "en",
    "transcription_error":    None,
    "frame_analyses":         None,
    "frame_analyses_path":    None,
    "frame_analysis_error":   None,
    "ocr_results":            None,
    "ocr_results_path":       None,
    "ocr_error":              None,
    "combined_analysis":      combined_analysis,
    "combined_analysis_path": f"{PROCESSED_DIR}/combined_analysis.json",
    "combination_error":      None,
    "report":                 None,
    "report_path":            None,
    "report_txt_path":        None,
    "report_error":           None,
}

result = report_node(state)

print(f"\n── Report Node Results ───────────────────────────────")
print(f"  report_path     : {result['report_path']}")
print(f"  report_txt_path : {result['report_txt_path']}")
print(f"  error           : {result['report_error']}")