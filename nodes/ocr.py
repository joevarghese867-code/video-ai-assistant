"""
nodes/ocr.py

LangGraph Node: OCR (Text Extraction from Frames)
Uses EasyOCR to extract text from video frames with timestamps.
Deduplicates consecutive identical text and saves ocr_results.json.
"""

import json
from pathlib import Path
from typing import Optional

import easyocr

from state import VideoState
import warnings
from thefuzz import fuzz

warnings.filterwarnings("ignore", message=".*pin_memory.*")


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

LANGUAGES = ["en"]          # add more if needed e.g. ["en", "fr"]
MIN_CONFIDENCE = 0.4        # discard text below this confidence score
MIN_TEXT_LENGTH = 2         # discard single characters / noise


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_frame_second(filename: str) -> Optional[float]:
    """
    Extract the timestamp in seconds from a frame filename.
    e.g. frame_0005_00m05s.png → 5.0
    """
    try:
        parts = Path(filename).stem.split("_")  # ['frame', '0005', '00m05s']
        timecode = parts[2]
        minutes = int(timecode[:2])
        secs = int(timecode[3:5])
        return float(minutes * 60 + secs)
    except (IndexError, ValueError):
        return None


def _seconds_to_timecode(seconds: float) -> str:
    """Convert float seconds to HH:MM:SS.000 string."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:06.3f}"


def _extract_text_from_frame(reader: easyocr.Reader, frame_path: Path) -> list:
    """
    Run EasyOCR on a single frame.
    Returns list of dicts with text and confidence.
    """
    results = reader.readtext(str(frame_path))
    texts = []
    for (_, text, confidence) in results:
        text = text.strip()
        if confidence >= MIN_CONFIDENCE and len(text) >= MIN_TEXT_LENGTH:
            texts.append({
                "text": text,
                "confidence": round(confidence, 3),
            })
    return texts



SIMILARITY_THRESHOLD = 85  # treat texts as same if 85%+ similar

def _are_same_text(a: str, b: str) -> bool:
    """Return True if two strings are similar enough to be considered the same."""
    return fuzz.ratio(a.lower(), b.lower()) >= SIMILARITY_THRESHOLD


def _deduplicate_ocr(raw_results: list) -> list:
    if not raw_results:
        return []

    deduplicated = []
    active = {}  # canonical_text → {first_seen, last_seen, confidence, frame}

    for entry in raw_results:
        second = entry["second"]
        frame = entry["frame"]
        current_texts = {item["text"]: item["confidence"] for item in entry["texts"]}

        # Match current texts to active texts using fuzzy matching
        matched_active = set()
        matched_current = set()

        for curr_text in current_texts:
            for active_text in active:
                if _are_same_text(curr_text, active_text):
                    # Update the active block's last seen time
                    active[active_text]["last_seen"] = second
                    matched_active.add(active_text)
                    matched_current.add(curr_text)
                    break

        # Close active blocks that didn't match anything current
        disappeared = [t for t in active if t not in matched_active]
        for text in disappeared:
            block = active.pop(text)
            deduplicated.append({
                "text": text,
                "first_seen": _seconds_to_timecode(block["first_seen"]),
                "last_seen": _seconds_to_timecode(block["last_seen"]),
                "first_seen_seconds": block["first_seen"],
                "last_seen_seconds": block["last_seen"],
                "confidence": block["confidence"],
                "frame": block["frame"],
            })

        # Open new blocks for unmatched current texts
        for text, confidence in current_texts.items():
            if text not in matched_current:
                active[text] = {
                    "first_seen": second,
                    "last_seen": second,
                    "confidence": confidence,
                    "frame": frame,
                }

    # Flush remaining active blocks
    for text, block in active.items():
        deduplicated.append({
            "text": text,
            "first_seen": _seconds_to_timecode(block["first_seen"]),
            "last_seen": _seconds_to_timecode(block["last_seen"]),
            "first_seen_seconds": block["first_seen"],
            "last_seen_seconds": block["last_seen"],
            "confidence": block["confidence"],
            "frame": block["frame"],
        })

    deduplicated.sort(key=lambda x: x["first_seen_seconds"])
    return deduplicated


# ---------------------------------------------------------------------------
# Node
# ---------------------------------------------------------------------------

def ocr_node(state: VideoState) -> VideoState:
    """
    LangGraph node — extracts and deduplicates on-screen text from frames.

    Inputs from state:  frames_dir, processed_dir
    Outputs to state:   ocr_results, ocr_results_path
    """
    frames_dir = state.get("frames_dir")
    processed_dir = state.get("processed_dir")

    if not frames_dir or not Path(frames_dir).exists():
        return {**state, "ocr_error": f"Frames dir not found: {frames_dir}"}

    frames = sorted(Path(frames_dir).glob("*.png"))
    if not frames:
        return {**state, "ocr_error": "No frames found"}

    print(f"[ocr] Loading EasyOCR (first run downloads model ~100MB)...")
    reader = easyocr.Reader(LANGUAGES, gpu=False, verbose=False)

    print(f"[ocr] Running OCR on {len(frames)} frames...")

    raw_results = []
    for i, frame_path in enumerate(frames):
        second = _parse_frame_second(frame_path.name)
        if second is None:
            continue

        texts = _extract_text_from_frame(reader, frame_path)

        if texts:
            raw_results.append({
                "second": second,
                "frame": frame_path.name,
                "texts": texts,
            })

        if (i + 1) % 20 == 0:
            print(f"[ocr] Processed {i + 1}/{len(frames)} frames...")

    print(f"[ocr] {len(raw_results)} frames had text, deduplicating...")

    ocr_results = _deduplicate_ocr(raw_results)

    print(f"[ocr] {len(ocr_results)} unique text appearances found")

    # Save ocr_results.json
    output_path = Path(processed_dir) / "ocr_results.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(ocr_results, f, indent=2, ensure_ascii=False)

    print(f"[ocr] ✅ Saved: {output_path}")

    return {
        **state,
        "ocr_results": ocr_results,
        "ocr_results_path": str(output_path),
        "ocr_error": None,
    }