"""
Signal 1: YouTube heatmap (Most Replayed) → per-bin score.
"""
from __future__ import annotations

import logging

import numpy as np

from ..utils import STEP, percentile_norm

logger = logging.getLogger("shorts")


def extract_heatmap_signal(
    heatmap_data: list[dict] | None,
    duration: float,
) -> np.ndarray | None:
    """
    Convert YouTube heatmap data to a per-bin signal array.
    Returns None if heatmap data is not available.
    
    heatmap_data: list of {start_time, end_time, value} dicts from yt-dlp.
    """
    if not heatmap_data:
        return None

    n_bins = int(duration / STEP) + 1
    signal = np.zeros(n_bins, dtype=np.float32)

    for point in heatmap_data:
        try:
            start = float(point.get("start_time", 0))
            end = float(point.get("end_time", start + 1))
            value = float(point.get("value", 0))
        except (TypeError, ValueError):
            continue

        bin_start = max(0, int(start / STEP))
        bin_end = min(n_bins, int(end / STEP) + 1)
        signal[bin_start:bin_end] = np.maximum(signal[bin_start:bin_end], value)

    if signal.max() < 1e-9:
        logger.info("Heatmap data was all zeros")
        return None

    logger.info(f"Heatmap signal extracted: {n_bins} bins, peak={signal.max():.3f}")
    return percentile_norm(signal)
