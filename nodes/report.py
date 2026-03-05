"""
nodes/report.py

LangGraph Node: Video Report
Formats the combined analysis into a clean, user-facing report.
No AI calls — purely formats what's already in state.
Saves report.json and report.txt to processed_dir.
"""

import json
from pathlib import Path

from state import VideoState


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _format_duration(seconds: float) -> str:
    """Convert seconds to human readable duration."""
    minutes = int(seconds // 60)
    secs = int(seconds % 60)
    if minutes == 0:
        return f"{secs}s"
    return f"{minutes}m {secs}s"


def _build_report(
    combined_analysis: dict,
    video_metadata: dict,
    video_filename: str,
    transcript_language: str,
) -> dict:
    """
    Extract only the user-facing fields from combined_analysis
    into a clean report dict.
    """
    return {
        "title": Path(video_filename).stem,
        "video_info": {
            "duration": _format_duration(video_metadata.get("duration_seconds", 0)),
            "duration_seconds": video_metadata.get("duration_seconds"),
            "resolution": video_metadata.get("resolution"),
            "language": transcript_language or "unknown",
            "tone": combined_analysis.get("tone"),
        },
        "summary": combined_analysis.get("summary"),
        "topics": combined_analysis.get("topics", []),
        "chapters": [
            {
                "title": ch["title"],
                "start_time": ch["start_time"],
                "end_time": ch["end_time"],
                "summary": ch["summary"],
            }
            for ch in combined_analysis.get("chapters", [])
        ],
        "key_moments": [
            {
                "timestamp": km["timestamp"],
                "title": km["title"],
                "description": km["description"],
            }
            for km in combined_analysis.get("key_moments", [])
        ],
        "keywords": combined_analysis.get("keywords", []),
    }


def _format_report_txt(report: dict) -> str:
    """Format the report dict into a clean human-readable text."""
    lines = []

    # Header
    lines.append("━" * 60)
    lines.append(f"📹  {report['title']}")
    lines.append("━" * 60)

    # Video info
    info = report["video_info"]
    lines.append(f"Duration  : {info['duration']}")
    lines.append(f"Resolution: {info['resolution']}")
    lines.append(f"Language  : {info['language'].capitalize()}")
    lines.append(f"Tone      : {info['tone']}")
    lines.append("")

    # Summary
    lines.append("📝  SUMMARY")
    lines.append("─" * 60)
    lines.append(report["summary"])
    lines.append("")

    # Topics
    lines.append("🏷️   TOPICS")
    lines.append("─" * 60)
    lines.append("  •  " + "\n  •  ".join(report["topics"]))
    lines.append("")

    # Chapters
    lines.append(f"📖  CHAPTERS  ({len(report['chapters'])})")
    lines.append("─" * 60)
    for ch in report["chapters"]:
        lines.append(f"  [{ch['start_time']} → {ch['end_time']}]  {ch['title']}")
        lines.append(f"    {ch['summary']}")
        lines.append("")

    # Key Moments
    lines.append(f"⭐  KEY MOMENTS  ({len(report['key_moments'])})")
    lines.append("─" * 60)
    for km in report["key_moments"]:
        lines.append(f"  [{km['timestamp']}]  {km['title']}")
        lines.append(f"    {km['description']}")
        lines.append("")

    # Keywords
    lines.append("🔑  KEYWORDS")
    lines.append("─" * 60)
    lines.append("  " + "  •  ".join(report["keywords"]))
    lines.append("")
    lines.append("━" * 60)

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Node
# ---------------------------------------------------------------------------

def report_node(state: VideoState) -> VideoState:
    """
    LangGraph node — formats combined analysis into a clean user-facing report.

    Inputs from state:  combined_analysis, video_metadata,
                        video_filename, transcript_language, processed_dir
    Outputs to state:   report, report_path, report_txt_path
    """
    combined_analysis = state.get("combined_analysis")
    video_metadata = state.get("video_metadata")
    video_filename = state.get("video_filename", "video")
    transcript_language = state.get("transcript_language", "unknown")
    processed_dir = state.get("processed_dir")

    if not combined_analysis:
        return {**state, "report_error": "No combined_analysis found in state"}
    if not processed_dir:
        return {**state, "report_error": "No processed_dir found in state"}

    print(f"[report] Generating report for: {video_filename}")

    try:
        # Build structured report
        report = _build_report(
            combined_analysis,
            video_metadata or {},
            video_filename,
            transcript_language,
        )

        # Format as readable text
        report_txt = _format_report_txt(report)

        # Save report.json
        json_path = Path(processed_dir) / "report.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

        # Save report.txt
        txt_path = Path(processed_dir) / "report.txt"
        txt_path.write_text(report_txt, encoding="utf-8")

        print(f"[report] ✅ Report saved: {txt_path}")

        # Print to console so user sees it immediately
        print("\n" + report_txt)

        return {
            **state,
            "report": report,
            "report_path": str(json_path),
            "report_txt_path": str(txt_path),
            "report_error": None,
        }

    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {exc}"
        print(f"[report] ❌ Error: {error_msg}")
        return {
            **state,
            "report": None,
            "report_path": None,
            "report_txt_path": None,
            "report_error": error_msg,
        }