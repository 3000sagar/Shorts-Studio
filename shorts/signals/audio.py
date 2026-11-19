"""
Signal 3: Audio analysis — loudness jumps vs rolling baseline, peaks,
sudden silence-then-burst.  Uses ffmpeg + numpy (librosa optional for onset).
"""
from __future__ import annotations

import logging
import subprocess
from pathlib import Path

import numpy as np

from ..utils import STEP, percentile_norm, robust_zscore, smooth, cache_dir, file_hash, save_cache_npy, load_cached_npy

logger = logging.getLogger("shorts")

SR = 16000  # sample rate for analysis


def _extract_pcm(video_path: Path) -> np.ndarray:
    """Extract mono 16kHz PCM via ffmpeg, return float32 array."""
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(video_path),
        "-vn", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        logger.error(f"ffmpeg audio extraction failed: {proc.stderr.decode()}")
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(proc.stdout, dtype=np.float32)


def _rms_per_bin(pcm: np.ndarray, step: float = STEP) -> np.ndarray:
    """RMS loudness per time bin."""
    win = int(SR * step)
    if len(pcm) < win:
        return np.zeros(0)
    n_bins = len(pcm) // win
    trimmed = pcm[:n_bins * win].reshape(n_bins, win)
    return np.sqrt((trimmed ** 2).mean(axis=1))


def _loudness_jump(rms: np.ndarray, baseline_window: float = 10.0) -> np.ndarray:
    """
    Loudness jump: current bin RMS vs a rolling local baseline.
    Positive = louder than recent average.
    """
    baseline = smooth(rms, baseline_window)
    # Avoid division by zero
    safe_base = np.maximum(baseline, 1e-9)
    jump = (rms - baseline) / safe_base
    return jump


def _silence_then_burst(rms: np.ndarray, silence_gap: float = 1.5) -> np.ndarray:
    """
    Detect sudden silence-then-burst patterns.
    Returns a signal that peaks at the burst after a silence.
    """
    gap_bins = max(1, int(silence_gap / STEP))
    n = len(rms)
    signal = np.zeros(n, dtype=np.float32)

    # Find "quiet" threshold: 15th percentile of RMS
    quiet_thresh = np.percentile(rms, 15)

    for i in range(gap_bins, n):
        # Check if the preceding gap_bins were quiet
        preceding = rms[max(0, i - gap_bins):i]
        if preceding.max() <= quiet_thresh:
            # This is a burst after silence — score by how loud the burst is
            signal[i] = rms[i]

    return signal


def extract_audio_signal(
    video_path: Path,
    cfg: dict,
    project_root: Path,
) -> np.ndarray | None:
    """
    Multi-component audio analysis returning a combined, normalised per-bin signal.
    Components: RMS peaks, loudness jumps vs baseline, silence-then-burst.
    """
    audio_cfg = cfg.get("signals", {}).get("audio", {})
    baseline_window = float(audio_cfg.get("baseline_window", 10.0))
    silence_gap = float(audio_cfg.get("silence_gap", 1.5))

    # Check cache
    cdir = cache_dir(project_root)
    fh = file_hash(video_path)
    cache_path = cdir / f"{fh}_audio.npy"
    cached = load_cached_npy(cache_path)
    if cached is not None:
        logger.info(f"Using cached audio signal ({len(cached)} bins)")
        return cached

    logger.info("Extracting audio signal...")
    pcm = _extract_pcm(video_path)
    if len(pcm) == 0:
        logger.warning("No audio data extracted")
        return None

    rms = _rms_per_bin(pcm)
    if len(rms) == 0:
        return None

    # Component 1: RMS peaks (absolute loudness)
    rms_norm = percentile_norm(rms)

    # Component 2: Loudness jumps vs rolling baseline
    jump = _loudness_jump(rms, baseline_window)
    jump_norm = percentile_norm(np.clip(jump, 0, None))

    # Component 3: Silence-then-burst
    stb = _silence_then_burst(rms, silence_gap)
    stb_norm = percentile_norm(stb) if stb.max() > 1e-9 else np.zeros_like(stb)

    # Combine: peaks 0.3, jumps 0.4, silence-burst 0.3
    combined = 0.3 * rms_norm + 0.4 * jump_norm + 0.3 * stb_norm
    result = smooth(combined, 3.0)

    save_cache_npy(cache_path, result)
    logger.info(f"Audio signal extracted: {len(result)} bins")
    return result
