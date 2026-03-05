import os
import re
import shutil
from pathlib import Path
from urllib.parse import urlparse

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def _is_youtube_url(source: str) -> bool:
    parsed = urlparse(source)
    return parsed.scheme in ("http", "https") and any(
        d in parsed.netloc
        for d in ("youtube.com", "youtu.be", "www.youtube.com", "m.youtube.com")
    )


def _sanitize_filename(name: str) -> str:
    return re.sub(r'[\\/*?:"<>|]', "_", name)


def _download_youtube(url: str) -> dict:
    try:
        import yt_dlp
    except ImportError:
        raise RuntimeError("yt-dlp is not installed. Run: pip install yt-dlp")

    ydl_opts = {
    "format": "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
    "outtmpl": str(DATA_DIR / "%(title)s.%(ext)s"),
    "quiet": True,
    "no_warnings": True,
    "merge_output_format": "mp4",
}

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        title = _sanitize_filename(info.get("title", "video"))
        ext = info.get("ext", "mp4")
        video_path = DATA_DIR / f"{title}.{ext}"

        if not video_path.exists():
            candidates = sorted(DATA_DIR.glob(f"{title}*"))
            if candidates:
                video_path = candidates[0]
            else:
                raise RuntimeError(f"Downloaded file not found for: {title}")

        return {
            "video_path": str(video_path),
            "video_filename": video_path.name,
            "metadata": {
                "title": info.get("title"),
                "duration": info.get("duration"),
                "uploader": info.get("uploader"),
                "source": "youtube",
                "original_url": url,
            },
        }


def _handle_upload(file_path: str) -> dict:
    src = Path(file_path)
    if not src.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    SUPPORTED = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".flv", ".wmv"}
    if src.suffix.lower() not in SUPPORTED:
        raise ValueError(f"Unsupported format '{src.suffix}'. Supported: {', '.join(SUPPORTED)}")

    dest = DATA_DIR / src.name
    counter = 1
    while dest.exists():
        dest = DATA_DIR / f"{src.stem}_{counter}{src.suffix}"
        counter += 1

    shutil.copy2(src, dest)

    return {
        "video_path": str(dest),
        "video_filename": dest.name,
        "metadata": {
            "original_filename": src.name,
            "file_size_bytes": dest.stat().st_size,
            "source": "upload",
        },
    }


def ingest_video(source: str) -> dict:
    """
    Call this before running the LangGraph pipeline.

    Args:
        source: YouTube URL or local file path

    Returns:
        {
            "video_path": str,       # absolute path inside /data
            "video_filename": str,
            "metadata": dict,
        }
    """
    source = source.strip()
    if not source:
        raise ValueError("No source provided.")

    if _is_youtube_url(source):
        print(f"[ingest] Downloading from YouTube: {source}")
        result = _download_youtube(source)
    else:
        print(f"[ingest] Copying uploaded file: {source}")
        result = _handle_upload(source)

    print(f"[ingest] ✅ Ready at: {result['video_path']}")
    return result