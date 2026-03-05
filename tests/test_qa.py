"""
tests/test_qa.py

Run: python -m tests.test_qa

Loads report.json and combined_analysis.json and starts the Q&A session.
"""

import json
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

from nodes.qa import qa_node

PROCESSED_DIR = "data/processed/NO EXCUSES - Best Motivational Video"


def load_json(filename):
    path = Path(PROCESSED_DIR) / filename
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    print(f"Warning: {filename} not found, using None")
    return None


report            = load_json("report.json")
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
    "report":                 report,
    "report_path":            f"{PROCESSED_DIR}/report.json",
    "report_txt_path":        f"{PROCESSED_DIR}/report.txt",
    "report_error":           None,
    "qa_history":             None,
    "qa_error":               None,
}

result = qa_node(state)

print(f"\n── Q&A Session Results ───────────────────────────────")
print(f"  turns : {len(result['qa_history']) // 2 if result['qa_history'] else 0}")
print(f"  error : {result['qa_error']}")