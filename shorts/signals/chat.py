"""
Signal 2: Live-chat message-rate spikes.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from ..utils import STEP, percentile_norm, smooth

logger = logging.getLogger("shorts")


def _parse_chat_timestamps(chat_path: Path) -> list[float]:
    """Parse chat JSON and extract message timestamps in seconds."""
    timestamps: list[float] = []
    try:
        with open(chat_path, encoding="utf-8") as f:
            # yt-dlp live_chat can be JSON lines or a single JSON array
            content = f.read().strip()
            if content.startswith("["):
                items = json.loads(content)
            else:
                items = []
                for line in content.split("\n"):
                    line = line.strip()
                    if line:
                        try:
                            items.append(json.loads(line))
                        except json.JSONDecodeError:
                            continue

        for item in items:
            # yt-dlp live_chat format: each action has a replayChatItemAction
            # with videoOffsetTimeMsec
            ts = None
            if "replayChatItemAction" in item:
                action = item["replayChatItemAction"]
                ts_ms = action.get("videoOffsetTimeMsec")
                if ts_ms is not None:
                    ts = float(ts_ms) / 1000.0
            elif "video_offset_time_msec" in item:
                ts = float(item["video_offset_time_msec"]) / 1000.0
            elif "time_in_seconds" in item:
                ts = float(item["time_in_seconds"])
            elif "videoOffsetTimeMsec" in item:
                ts = float(item["videoOffsetTimeMsec"]) / 1000.0

            if ts is not None and ts >= 0:
                timestamps.append(ts)

    except (OSError, json.JSONDecodeError) as e:
        logger.warning(f"Failed to parse chat file: {e}")
        return []

    return sorted(timestamps)


def extract_chat_signal(
    chat_path: Path | None,
    duration: float,
) -> np.ndarray | None:
    """
    Convert chat replay to a message-rate-per-bin signal.
    Returns None if chat data is not available.
    """
    if chat_path is None or not chat_path.exists():
        return None

    timestamps = _parse_chat_timestamps(chat_path)
    if len(timestamps) < 20:
        logger.info(f"Chat replay too sparse ({len(timestamps)} messages), skipping")
        return None

    n_bins = int(duration / STEP) + 1
    counts = np.zeros(n_bins, dtype=np.float32)

    for ts in timestamps:
        idx = int(ts / STEP)
        if 0 <= idx < n_bins:
            counts[idx] += 1

    # Smooth with a 10-second window to get a rate signal
    rate = smooth(counts, 10.0)

    if rate.max() < 1e-9:
        return None

    logger.info(f"Chat signal extracted: {len(timestamps)} messages, {n_bins} bins")
    return percentile_norm(rate)
