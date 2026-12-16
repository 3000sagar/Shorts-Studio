"""
Download videos via yt-dlp with caching, extract heatmap and live-chat data.
"""
from __future__ import annotations

import json
import importlib.util
import logging
import re
import shutil
import subprocess
import sys
from typing import Callable
from pathlib import Path

logger = logging.getLogger("shorts")


class DownloadError(RuntimeError):
    """A source download or validation failed with a user-actionable message."""


YOUTUBE_FORMAT = (
    "bestvideo[protocol^=http][height<=1440]+bestaudio[protocol^=http]/"
    "best[protocol^=http][height<=1440]/best[protocol^=http]"
)


def _ytdlp_command() -> list[str]:
    """Prefer the yt-dlp package in this Python environment over a stale PATH exe."""
    if importlib.util.find_spec("yt_dlp") is not None:
        return [sys.executable, "-m", "yt_dlp"]
    executable = shutil.which("yt-dlp") or shutil.which(
        "yt-dlp", path=str(Path(sys.executable).parent),
    )
    if executable:
        return [executable]
    raise DownloadError(
        "yt-dlp is not installed in this environment. Run "
        r".\venv\Scripts\python.exe -m pip install -r requirements.txt"
    )


def _youtube_runtime_args() -> list[str]:
    """Enable yt-dlp's YouTube challenge solver when a supported JS runtime exists."""
    if shutil.which("deno"):
        return []  # yt-dlp enables Deno automatically
    node = shutil.which("node")
    if not node:
        logger.warning(
            "No Deno or Node.js runtime found. YouTube may hide formats or return 403; "
            "install Deno 2.3+ or Node.js 22+."
        )
        return []
    try:
        result = subprocess.run([node, "--version"], capture_output=True, text=True, timeout=5)
        match = re.search(r"v?(\d+)", result.stdout.strip())
        if result.returncode == 0 and match and int(match.group(1)) >= 22:
            return ["--js-runtimes", f"node:{node}"]
    except (OSError, subprocess.TimeoutExpired):
        pass
    logger.warning("Node.js 22+ is required for yt-dlp's YouTube challenge solver; install Deno 2.3+ or Node.js 22+.")
    return []


def _video_height(path: Path) -> int | None:
    """Return a video's encoded height when ffprobe is available."""
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=height", "-of", "default=nw=1:nk=1", str(path)],
            capture_output=True, text=True, timeout=15,
        )
        return int(result.stdout.strip()) if result.returncode == 0 else None
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def _check_ytdlp() -> None:
    _ytdlp_command()


def is_url(source: str) -> bool:
    return source.startswith("http://") or source.startswith("https://")


def download_video(
    source: str,
    cache_root: Path,
    on_stage: Callable[[str], None] | None = None,
) -> tuple[Path, dict | None]:
    """
    Download video + info JSON via yt-dlp. Returns (video_path, info_dict).
    For local files, returns (path, None).
    Caches downloads by video ID.
    """
    if not is_url(source):
        p = Path(source)
        if not p.exists():
            sys.exit(f"File not found: {p}")
        if _video_height(p) is None:
            sys.exit(f"Source file has no readable video stream: {p}")
        return p, None

    _check_ytdlp()
    dl_dir = cache_root / "downloads"
    dl_dir.mkdir(parents=True, exist_ok=True)

    # First get info without downloading to check cache
    if on_stage:
        on_stage("Checking the video source")
    logger.info("Fetching video info...")
    info_cmd = [
        *_ytdlp_command(),
        *_youtube_runtime_args(),
        "--no-download",
        "--print-json",
        "--no-warnings",
        source,
    ]
    result = subprocess.run(info_cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise DownloadError(f"yt-dlp could not read this source: {result.stderr.strip()}")

    try:
        info = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise DownloadError("yt-dlp returned invalid video information. Update yt-dlp and retry.") from exc
    video_id = info.get("id", "unknown")

    # Check if already downloaded
    video_dir = dl_dir / video_id
    video_dir.mkdir(parents=True, exist_ok=True)

    # Save info JSON
    info_path = video_dir / "info.json"
    info_path.write_text(json.dumps(info, ensure_ascii=False), encoding="utf-8")

    # Check for existing completed video file (ignore .part, .ytdl, etc.)
    existing = [p for p in video_dir.glob("video.*") if not p.name.endswith((".part", ".ytdl", ".temp"))]
    available_heights = []
    for item in info.get("formats", []):
        if not item.get("height") or item.get("vcodec") in (None, "none"):
            continue
        try:
            available_heights.append(int(item["height"]))
        except (TypeError, ValueError):
            continue
    best_available = max(available_heights, default=0)
    cached_videos = [(path, _video_height(path)) for path in existing]
    cached_videos = [(path, height) for path, height in cached_videos if height is not None]
    for old in existing:
        if not any(path == old for path, _ in cached_videos):
            logger.warning("Ignoring cached download without a readable video stream: %s", old.name)
            old.unlink(missing_ok=True)

    if cached_videos:
        cached_path, cached_height = max(cached_videos, key=lambda item: item[1])
        if not (cached_height < 720 and best_available >= 720):
            logger.info(f"Using cached download: {cached_path} ({cached_height}p)")
            return cached_path, info
        logger.info(
            f"Cached source is {cached_height}p but {best_available}p is available; "
            "replacing it with a higher-resolution download."
        )
        for old in existing:
            old.unlink(missing_ok=True)

    # Download
    if on_stage:
        on_stage("Downloading the best available source video")
    logger.info(f"Downloading video '{info.get('title', video_id)}'...")
    dl_cmd = [
        *_ytdlp_command(),
        *_youtube_runtime_args(),
        "-f", YOUTUBE_FORMAT,
        "--merge-output-format", "mp4",
        "-o", str(video_dir / "video.%(ext)s"),
        "--no-warnings",
        source,
    ]
    proc = subprocess.run(dl_cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        details = (proc.stderr or proc.stdout or "").strip()
        if "403" in details or "Forbidden" in details:
            raise DownloadError(
                "YouTube rejected the selected stream (HTTP 403). Updated yt-dlp and direct "
                "HTTPS formats were tried. Update yt-dlp, ensure Deno 2.3+ or Node.js 22+ "
                "is available, then retry; if it still fails, open the video in a browser "
                "and confirm it plays in your region/account."
            )
        raise DownloadError(f"yt-dlp could not download this source: {details[-1200:]}")

    downloaded = [p for p in video_dir.glob("video.*") if not p.name.endswith((".part", ".ytdl", ".temp"))]
    if not downloaded:
        raise DownloadError("yt-dlp finished without producing a video file.")
    valid_downloads = [(path, _video_height(path)) for path in downloaded]
    valid_downloads = [(path, height) for path, height in valid_downloads if height is not None]
    if not valid_downloads:
        for path in downloaded:
            path.unlink(missing_ok=True)
        raise DownloadError("yt-dlp finished without a readable video stream. Update yt-dlp and retry.")
    downloaded_path, actual_height = max(valid_downloads, key=lambda item: item[1])
    logger.info(f"Downloaded: {downloaded_path} ({actual_height}p)")
    return downloaded_path, info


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
    live_status = str(info.get("live_status") or "").lower()
    has_chat = (
        info.get("was_live", False)
        or live_status in {"is_live", "was_live", "post_live"}
        or info.get("live_chat", False)
    )
    # Also check subtitles for live_chat
    subs = info.get("subtitles", {})
    has_chat = has_chat or "live_chat" in subs

    if not has_chat:
        logger.info("No live chat replay available (source live_status=%s)", live_status or "unknown")
        return None

    logger.info("Downloading live chat replay...")
    chat_cmd = [
        *_ytdlp_command(),
        *_youtube_runtime_args(),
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
