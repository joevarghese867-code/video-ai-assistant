"""
tests/test_video_processing.py

Run: python -m tests.test_video_processing
"""

from utils.video_ingestion import ingest_video
from nodes.video_processing import video_processing_node

source = "https://youtu.be/wnHW6o8WMas?si=Sscmx2S5mapkX_Xv"

# Step 1: ingest
video_info = ingest_video(source)

# Step 2: run node
state = {
    "video_path":     video_info["video_path"],
    "video_filename": video_info["video_filename"],
    "metadata":       video_info["metadata"],
    "processed_dir":  None,
    "audio_path":     None,
    "frames_dir":     None,
    "scenes":         None,
    "video_metadata": None,
    "processing_error": None,
}

result = video_processing_node(state)

print("\n── Results ───────────────────────────────────────────")
print(f"  processed_dir : {result['processed_dir']}")
print(f"  audio_path    : {result['audio_path']}")
print(f"  frames_dir    : {result['frames_dir']}")
print(f"  video_metadata: {result['video_metadata']}")
print(f"  scenes count  : {len(result['scenes']) if result['scenes'] else 0}")
print(f"  error         : {result['processing_error']}")