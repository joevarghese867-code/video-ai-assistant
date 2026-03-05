"""
nodes/transcription.py

LangGraph Node: Audio Transcription (STT)
Uses faster-whisper to transcribe audio with word-level timestamps.
Saves transcript.json and transcript.txt to processed_dir.
"""

import json
from pathlib import Path
from typing import Optional
from faster_whisper import WhisperModel

from state import VideoState


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

# Model sizes: tiny, base, small, medium, large-v2, large-v3
# tiny/base  → fast, less accurate  (good for testing)
# small      → good balance         (recommended default)
# medium     → more accurate, slower
# large-v3   → best accuracy, needs more RAM
WHISPER_MODEL_SIZE = "small"
DEVICE = "cpu"          # change to "cuda" if you have a GPU
COMPUTE_TYPE = "int8"   # int8 = fastest on CPU, float16 for GPU


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _format_timestamp(seconds: float) -> str:
    """Convert float seconds to HH:MM:SS.mmm string."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:06.3f}"


def _transcribe_audio(audio_path: str) -> dict:
    """
    Run faster-whisper on the audio file.
    Returns dict with segments list and full_text.
    """
    print(f"[transcription] Loading Whisper model ({WHISPER_MODEL_SIZE})...")
    model = WhisperModel(WHISPER_MODEL_SIZE, device=DEVICE, compute_type=COMPUTE_TYPE)

    print(f"[transcription] Transcribing: {audio_path}")
    segments_raw, info = model.transcribe(
        audio_path,
        beam_size=5,
        word_timestamps=True,   # get word-level timestamps
        vad_filter=True,        # filter out silence
        vad_parameters=dict(min_silence_duration_ms=500),
    )

    print(f"[transcription] Detected language: {info.language} (probability: {info.language_probability:.2f})")

    segments = []
    full_text_parts = []

    for segment in segments_raw:
        words = []
        if segment.words:
            for word in segment.words:
                words.append({
                    "word": word.word.strip(),
                    "start": round(word.start, 3),
                    "end": round(word.end, 3),
                    "probability": round(word.probability, 3),
                })

        seg_dict = {
            "segment_id": segment.id,
            "start": round(segment.start, 3),
            "end": round(segment.end, 3),
            "start_timecode": _format_timestamp(segment.start),
            "end_timecode": _format_timestamp(segment.end),
            "text": segment.text.strip(),
            "words": words,
            "avg_logprob": round(segment.avg_logprob, 3),
            "no_speech_prob": round(segment.no_speech_prob, 3),
        }
        segments.append(seg_dict)
        full_text_parts.append(segment.text.strip())

    return {
        "segments": segments,
        "full_text": " ".join(full_text_parts),
        "language": info.language,
        "language_probability": round(info.language_probability, 3),
        "duration": round(info.duration, 2),
    }


def _save_transcript_txt(segments: list, output_path: Path):
    """Save a human-readable transcript with timestamps."""
    lines = []
    for seg in segments:
        lines.append(f"[{seg['start_timecode']} --> {seg['end_timecode']}]")
        lines.append(seg["text"])
        lines.append("")
    output_path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Node
# ---------------------------------------------------------------------------

def transcription_node(state: VideoState) -> VideoState:
    """
    LangGraph node — transcribes audio to text with timestamps.

    Inputs from state:  audio_path, processed_dir
    Outputs to state:   transcript, transcript_path, full_text
    """
    audio_path = state.get("audio_path", "")
    processed_dir = state.get("processed_dir", "")

    if not audio_path or not Path(audio_path).exists():
        return {**state, "transcription_error": f"Audio file not found: {audio_path}"}

    print(f"[transcription] Starting transcription...")

    try:
        # Transcribe
        result = _transcribe_audio(audio_path)

        # Save transcript.json
        transcript_json_path = Path(processed_dir) / "transcript.json"
        with open(transcript_json_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)

        # Save transcript.txt (human readable)
        transcript_txt_path = Path(processed_dir) / "transcript.txt"
        _save_transcript_txt(result["segments"], transcript_txt_path)

        print(f"[transcription] ✅ {len(result['segments'])} segments transcribed")
        print(f"[transcription] Saved: {transcript_json_path}")

        return {
            **state,
            "transcript": result["segments"],
            "transcript_path": str(transcript_json_path),
            "full_text": result["full_text"],
            "transcript_language": result["language"],
            "transcription_error": None,
        }

    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {exc}"
        print(f"[transcription] ❌ Error: {error_msg}")
        return {
            **state,
            "transcript": None,
            "transcript_path": None,
            "full_text": None,
            "transcript_language": None,
            "transcription_error": error_msg,
        }