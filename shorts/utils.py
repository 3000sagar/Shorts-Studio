"""
Shared utilities: ffmpeg checks, caching, normalisation, time formatting.
"""
from __future__ import annotations

import hashlib
import json
import logging
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

logger = logging.getLogger("shorts")

STEP = 0.5  # seconds per analysis bin — shared across all signals


def check_ffmpeg() -> None:
    """Fail fast if ffmpeg / ffprobe are not on PATH."""
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            sys.exit(
                f"ERROR: '{tool}' not found on PATH.\n"
                f"Install ffmpeg and make sure both ffmpeg and ffprobe are accessible.\n"
                f"  Windows: winget install Gyan.FFmpeg\n"
                f"  macOS:   brew install ffmpeg"
            )


def probe_duration(path: Path) -> float:
    """Get video duration in seconds via ffprobe."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nw=1:nk=1", str(path)],
        capture_output=True, text=True, check=True,
    )
    return float(out.stdout.strip())


def fmt_time(t: float) -> str:
    """Format seconds as HH:MM:SS."""
    t = int(t)
    return f"{t // 3600:02d}:{(t % 3600) // 60:02d}:{t % 60:02d}"


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------

def robust_zscore(x: np.ndarray) -> np.ndarray:
    """Robust z-score using median and MAD (median absolute deviation)."""
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    # MAD scale factor for normal distribution
    scale = mad * 1.4826 if mad > 1e-9 else 1.0
    return (x - med) / scale


def percentile_norm(x: np.ndarray) -> np.ndarray:
    """Normalise to [0, 1] using 2nd and 98th percentiles."""
    p2, p98 = np.percentile(x, [2, 98])
    rng = p98 - p2
    if rng < 1e-9:
        return np.zeros_like(x)
    return np.clip((x - p2) / rng, 0.0, 1.0)


def smooth(x: np.ndarray, seconds: float, step: float = STEP) -> np.ndarray:
    """Moving-average smoothing, guaranteed to preserve array length."""
    if len(x) == 0:
        return x
    k = min(len(x), max(1, int(seconds / step)))
    if k <= 1:
        return x.copy()
    res = np.convolve(x, np.ones(k) / k, mode="same")
    return res[:len(x)]


# ---------------------------------------------------------------------------
# Caching
# ---------------------------------------------------------------------------

def cache_dir(project_root: Path) -> Path:
    d = project_root / "cache"
    d.mkdir(parents=True, exist_ok=True)
    return d


def file_hash(path: Path) -> str:
    """Fast hash of a file (first 64 MB + size)."""
    h = hashlib.sha256()
    h.update(str(path.stat().st_size).encode())
    with open(path, "rb") as f:
        h.update(f.read(64 * 1024 * 1024))
    return h.hexdigest()[:16]


def load_cached(cache_path: Path) -> dict | list | None:
    if cache_path.exists():
        try:
            return json.loads(cache_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None
    return None


def save_cache(cache_path: Path, data: dict | list) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(data), encoding="utf-8")


def load_cached_npy(cache_path: Path) -> np.ndarray | None:
    if cache_path.exists():
        try:
            return np.load(str(cache_path))
        except (OSError, ValueError):
            return None
    return None


def save_cache_npy(cache_path: Path, arr: np.ndarray) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(cache_path), arr)
