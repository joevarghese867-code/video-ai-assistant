"""
nodes/video_processing.py

LangGraph Node: Video Processing
Receives video_path from state, extracts:
  - audio (WAV, 16kHz mono) for STT
  - frames (1 per second) for OCR / visual understanding
  - scenes (cut detection) for alignment
  - video metadata (fps, resolution, duration)
"""

import json
import os
from pathlib import Path
from typing import Optional

import cv2
import ffmpeg
from scenedetect import open_video, SceneManager
from scenedetect.detectors import ContentDetector

from typing import TypedDict, List

from state import VideoState

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_processed_dir(video_path: str) -> Path:
    """Create data/processed/<video_stem>/ and return its Path."""
    video_stem = Path(video_path).stem
    # Strip unsafe chars from folder name
    safe_stem = "".join(c if c.isalnum() or c in " _-" else "_" for c in video_stem).strip()
    processed_dir = Path(video_path).parent / "processed" / safe_stem
    processed_dir.mkdir(parents=True, exist_ok=True)
    (processed_dir / "frames").mkdir(exist_ok=True)
    return processed_dir


def _extract_audio(video_path: str, processed_dir: Path) -> str:
    """
    Extract audio from video as 16kHz mono WAV (optimal for Whisper STT).
    Returns path to audio.wav.
    """
    audio_path = processed_dir / "audio.wav"
    (
        ffmpeg
        .input(video_path)
        .output(
            str(audio_path),
            ac=1,           # mono
            ar=16000,       # 16kHz — Whisper's native sample rate
            acodec="pcm_s16le",
            loglevel="error",
        )
        .overwrite_output()
        .run()
    )
    return str(audio_path)


def _extract_video_metadata(video_path: str) -> dict:
    """Use OpenCV to extract fps, resolution, duration, frame count."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration_seconds = total_frames / fps if fps > 0 else 0
    cap.release()

    return {
        "fps": round(fps, 3),
        "width": width,
        "height": height,
        "resolution": f"{width}x{height}",
        "total_frames": total_frames,
        "duration_seconds": round(duration_seconds, 2),
    }


def _extract_frames(video_path: str, processed_dir: Path, fps: float) -> str:
    """
    Extract 1 frame per second and save as PNG.
    Filename format: frame_0001_00m01s.png
    Returns path to frames directory.
    """
    frames_dir = processed_dir / "frames"
    cap = cv2.VideoCapture(video_path)
    frame_interval = int(fps)  # grab 1 frame every N frames = 1 per second
    frame_index = 0
    saved_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_index % frame_interval == 0:
            second = frame_index // frame_interval
            minutes = second // 60
            secs = second % 60
            filename = f"frame_{saved_count:04d}_{minutes:02d}m{secs:02d}s.png"
            cv2.imwrite(str(frames_dir / filename), frame)
            saved_count += 1

        frame_index += 1

    cap.release()
    return str(frames_dir)


def _detect_scenes(video_path: str) -> List[dict]:
    """
    Detect scene cuts using PySceneDetect ContentDetector.
    Returns a list of scene dicts with start/end times and frame numbers.
    """
    video = open_video(video_path)
    scene_manager = SceneManager()
    scene_manager.add_detector(ContentDetector(threshold=27.0))
    scene_manager.detect_scenes(video, show_progress=False)
    scene_list = scene_manager.get_scene_list()

    scenes = []
    for i, (start, end) in enumerate(scene_list):
        scenes.append({
            "scene_index": i,
            "start_frame": start.get_frames(),
            "end_frame": end.get_frames(),
            "start_time_seconds": round(start.get_seconds(), 3),
            "end_time_seconds": round(end.get_seconds(), 3),
            "start_timecode": start.get_timecode(),
            "end_timecode": end.get_timecode(),
        })

    return scenes


# ---------------------------------------------------------------------------
# Node
# ---------------------------------------------------------------------------

def video_processing_node(state: VideoState) -> VideoState:
    """
    LangGraph node — extracts audio, frames, scenes, and metadata from video.

    Inputs from state:  video_path, video_filename
    Outputs to state:   processed_dir, audio_path, frames_dir,
                        scenes, video_metadata, processing_error
    """
    video_path = state.get("video_path", "")

    if not video_path or not Path(video_path).exists():
        return {**state, "processing_error": f"Video file not found: {video_path}"}

    print(f"[video_processing] Starting: {state.get('video_filename')}")

    try:
        # 1. Create output directory
        processed_dir = _make_processed_dir(video_path)
        print(f"[video_processing] Output dir: {processed_dir}")

        # 2. Extract audio
        print("[video_processing] Extracting audio...")
        audio_path = _extract_audio(video_path, processed_dir)
        print(f"[video_processing] Audio saved: {audio_path}")

        # 3. Video metadata
        print("[video_processing] Reading video metadata...")
        video_metadata = _extract_video_metadata(video_path)
        print(f"[video_processing] {video_metadata['resolution']} @ {video_metadata['fps']}fps, {video_metadata['duration_seconds']}s")

        # Save metadata.json
        with open(processed_dir / "metadata.json", "w") as f:
            json.dump(video_metadata, f, indent=2)

        # 4. Extract frames (1 per second)
        print("[video_processing] Extracting frames (1/sec)...")
        frames_dir = _extract_frames(video_path, processed_dir, video_metadata["fps"])
        frame_count = len(list(Path(frames_dir).glob("*.png")))
        print(f"[video_processing] {frame_count} frames saved: {frames_dir}")

        # 5. Scene detection
        print("[video_processing] Detecting scenes...")
        scenes = _detect_scenes(video_path)
        print(f"[video_processing] {len(scenes)} scenes detected")

        # Save scenes.json
        with open(processed_dir / "scenes.json", "w") as f:
            json.dump(scenes, f, indent=2)

        print(f"[video_processing] ✅ Done")

        return {
            **state,
            "processed_dir": str(processed_dir),
            "audio_path": audio_path,
            "frames_dir": frames_dir,
            "frame_count": frame_count,
            "scenes": scenes,
            "video_metadata": video_metadata,
            "processing_error": None,
        }

    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {exc}"
        print(f"[video_processing] ❌ Error: {error_msg}")
        return {
            **state,
            "processed_dir": None,
            "audio_path": None,
            "frames_dir": None,
            "frame_count": None,
            "scenes": None,
            "video_metadata": None,
            "processing_error": error_msg,
        }