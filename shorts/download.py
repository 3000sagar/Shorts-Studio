"""
Download videos via yt-dlp with caching, extract heatmap and live-chat data.
"""
from __future__ import annotations

import json
import logging
import shutil
import subprocess
import sys
from pathlib import Path

logger = logging.getLogger("shorts")


def _check_ytdlp() -> None:
    if shutil.which("yt-dlp") is None and shutil.which("yt-dlp", path=str(Path(sys.executable).parent)) is None:
        sys.exit(
            "ERROR: 'yt-dlp' not found on PATH.\n"
            "  Install: pip install yt-dlp   or   winget install yt-dlp"
        )


def is_url(source: str) -> bool:
    return source.startswith("http://") or source.startswith("https://")


def download_video(source: str, cache_root: Path) -> tuple[Path, dict | None]:
    """
    Download video + info JSON via yt-dlp. Returns (video_path, info_dict).
    For local files, returns (path, None).
    Caches downloads by video ID.
    """
    if not is_url(source):
        p = Path(source)
        if not p.exists():
            sys.exit(f"File not found: {p}")
        return p, None

    _check_ytdlp()
    dl_dir = cache_root / "downloads"
    dl_dir.mkdir(parents=True, exist_ok=True)

    # First get info without downloading to check cache
    logger.info("Fetching video info...")
    info_cmd = [
        "yt-dlp",
        "--extractor-args", "youtube:player_client=android,web",
        "--no-download",
        "--print-json",
        "--no-warnings",
        source,
    ]
    result = subprocess.run(info_cmd, capture_output=True, text=True)
    if result.returncode != 0:
        sys.exit(f"yt-dlp info failed: {result.stderr.strip()}")

    info = json.loads(result.stdout)
    video_id = info.get("id", "unknown")

    # Check if already downloaded
    video_dir = dl_dir / video_id
    video_dir.mkdir(parents=True, exist_ok=True)

    # Save info JSON
    info_path = video_dir / "info.json"
    info_path.write_text(json.dumps(info, ensure_ascii=False), encoding="utf-8")

    # Check for existing completed video file (ignore .part, .ytdl, etc.)
    existing = [p for p in video_dir.glob("video.*") if not p.name.endswith((".part", ".ytdl", ".temp"))]
    if existing:
        logger.info(f"Using cached download: {existing[0]}")
        return existing[0], info

    # Download
    logger.info(f"Downloading video '{info.get('title', video_id)}'...")
    dl_cmd = [
        "yt-dlp",
        "--extractor-args", "youtube:player_client=android,web",
        "-f", "bestvideo[height<=1080]+bestaudio/best[height<=1080]/best",
        "--merge-output-format", "mp4",
        "-o", str(video_dir / "video.%(ext)s"),
        "--no-warnings",
        source,
    ]
    proc = subprocess.run(dl_cmd)
    if proc.returncode != 0:
        sys.exit("yt-dlp download failed. Try checking your internet connection or URL.")

    downloaded = [p for p in video_dir.glob("video.*") if not p.name.endswith((".part", ".ytdl", ".temp"))]
    if not downloaded:
        sys.exit("yt-dlp produced no output file.")
    logger.info(f"Downloaded: {downloaded[0]}")
    return downloaded[0], info


def extract_heatmap(info: dict | None) -> list[dict] | None:
    """
    Extract YouTube 'Most Replayed' heatmap from info dict.
    Returns list of {start_time, end_time, value} or None if not present.
    """
    if info is None:
        return None

    # yt-dlp puts heatmap data in 'heatmap' key (list of dicts)
    heatmap = info.get("heatmap")
    if heatmap and isinstance(heatmap, list) and len(heatmap) > 0:
        logger.info(f"Found heatmap data: {len(heatmap)} points")
        return heatmap

    # Sometimes nested under chapters or other keys
    for key in ("chapters", "heatmap_data"):
        data = info.get(key)
        if data and isinstance(data, list):
            # Check if items have heatmap-like structure
            if len(data) > 0 and "value" in data[0]:
                logger.info(f"Found heatmap data in '{key}': {len(data)} points")
                return data

    logger.info("No heatmap data found in video info")
    return None


def extract_live_chat(info: dict | None, cache_root: Path, source: str) -> Path | None:
    """
    Download live-chat replay if available.
    Returns path to chat JSON file or None.
    """
    if info is None:
        return None

    video_id = info.get("id", "unknown")
    chat_path = cache_root / "downloads" / video_id / "chat.json"

    if chat_path.exists():
        logger.info(f"Using cached chat replay: {chat_path}")
        return chat_path

    # Check if live chat is available
    has_chat = info.get("was_live", False) or info.get("live_chat", False)
    # Also check subtitles for live_chat
    subs = info.get("subtitles", {})
    has_chat = has_chat or "live_chat" in subs

    if not has_chat:
        logger.info("No live chat replay available")
        return None

    logger.info("Downloading live chat replay...")
    chat_cmd = [
        "yt-dlp",
        "--extractor-args", "youtube:player_client=android,web",
        "--skip-download",
        "--write-subs",
        "--sub-langs", "live_chat",
        "-o", str(cache_root / "downloads" / video_id / "chat"),
        "--no-warnings",
        source,
    ]
    result = subprocess.run(chat_cmd, capture_output=True, text=True)

    # yt-dlp writes chat as .live_chat.json
    chat_files = list((cache_root / "downloads" / video_id).glob("chat*.json"))
    if chat_files:
        # Rename to standard name
        chat_files[0].rename(chat_path)
        logger.info(f"Chat replay saved: {chat_path}")
        return chat_path

    logger.info("Could not download live chat replay")
    return None
