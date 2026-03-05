"""
tests/test_transcription.py

Run: python -m tests.test_transcription
"""

from nodes.transcription import transcription_node

# Point directly to already-processed files
state = {
    "video_path":          "data/NO EXCUSES - Best Motivational Video.mp4",
    "video_filename":      "NO EXCUSES - Best Motivational Video.mp4",
    "metadata":            {},
    "processed_dir":       "data/processed/NO EXCUSES - Best Motivational Video",
    "audio_path":          "data/processed/NO EXCUSES - Best Motivational Video/audio.wav",
    "frames_dir":          "data/processed/NO EXCUSES - Best Motivational Video/frames",
    "scenes":              None,
    "video_metadata":      None,
    "processing_error":    None,
    "transcript":          None,
    "transcript_path":     None,
    "full_text":           None,
    "transcript_language": None,
    "transcription_error": None,
}

state = transcription_node(state)

print("\n── Transcription Results ─────────────────────────────")
print(f"  language       : {state['transcript_language']}")
print(f"  segments       : {len(state['transcript']) if state['transcript'] else 0}")
print(f"  transcript_path: {state['transcript_path']}")
print(f"  error          : {state['transcription_error']}")
print(f"\n── First 3 Segments ──────────────────────────────────")
for seg in (state["transcript"] or [])[:3]:
    print(f"  [{seg['start_timecode']} --> {seg['end_timecode']}] {seg['text']}")