"""
tests/test_ocr.py

Run: python -m tests.test_ocr
"""

from nodes.ocr import ocr_node

PROCESSED_DIR = "data/processed/NO EXCUSES - Best Motivational Video"

state = {
    "video_path":          "data/NO EXCUSES - Best Motivational Video.mp4",
    "video_filename":      "NO EXCUSES - Best Motivational Video.mp4",
    "metadata":            {},
    "processed_dir":       PROCESSED_DIR,
    "audio_path":          f"{PROCESSED_DIR}/audio.wav",
    "frames_dir":          f"{PROCESSED_DIR}/frames",
    "scenes":              None,
    "video_metadata":      None,
    "processing_error":    None,
    "transcript":          None,
    "transcript_path":     None,
    "full_text":           None,
    "transcript_language": None,
    "transcription_error": None,
    "frame_analyses":      None,
    "frame_analyses_path": None,
    "frame_analysis_error": None,
    "ocr_results":         None,
    "ocr_results_path":    None,
    "ocr_error":           None,
}

result = ocr_node(state)

print("\n── OCR Results ───────────────────────────────────────")
print(f"  unique text appearances : {len(result['ocr_results']) if result['ocr_results'] else 0}")
print(f"  output path             : {result['ocr_results_path']}")
print(f"  error                   : {result['ocr_error']}")
print(f"\n── First 5 Text Appearances ──────────────────────────")
for item in (result["ocr_results"] or [])[:5]:
    print(f"  [{item['first_seen']} → {item['last_seen']}] \"{item['text']}\" (conf: {item['confidence']})")