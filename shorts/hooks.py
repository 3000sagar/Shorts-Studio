"""Select and reorder a short cold-open hook from inside a chosen clip."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .utils import STEP

HOOK_VERSION = 1
DEFAULT_HOOK_DURATION = 2.5


def select_hook_segment(
    clip_start: float,
    clip_end: float,
    combined_signal: np.ndarray | list[float] | None,
    words: list[dict[str, Any]] | None,
    duration: float = DEFAULT_HOOK_DURATION,
    step: float = STEP,
) -> dict[str, float] | None:
    """Find the strongest fixed-length window wholly inside a selected clip.

    The combined signal already blends available gameplay, audio, speech, chat,
    and heatmap signals. Nearby speech boundaries are included when they fit
    within a small expansion budget, so the teaser does not start or end mid-word.
    Returned ``start``/``end`` are absolute source times; offsets are relative to
    the selected clip for rendering and UI display.
    """
    if combined_signal is None or step <= 0 or duration <= 0 or clip_end <= clip_start:
        return None
    signal = np.asarray(combined_signal, dtype=np.float32)
    window_bins = max(1, int(round(duration / step)))
    if len(signal) < window_bins or clip_end - clip_start < duration:
        return None

    first = max(0, int(math.ceil((clip_start - 1e-8) / step)))
    last = min(
        len(signal) - window_bins,
        int(math.floor((clip_end - duration + 1e-8) / step)),
    )
    if last < first:
        return None

    best_start = first
    best_score = -math.inf
    for index in range(first, last + 1):
        value = float(np.mean(signal[index:index + window_bins]))
        if math.isfinite(value) and value > best_score:
            best_start, best_score = index, value
    if not math.isfinite(best_score) or best_score <= 0:
        return None

    start = best_start * step
    end = start + duration
    overlapping = [
        word for word in (words or [])
        if float(word.get("start", 0)) < end and float(word.get("end", 0)) > start
    ]
    crossing_start = [
        float(word["start"]) for word in overlapping
        if float(word["start"]) < start < float(word["end"])
    ]
    crossing_end = [
        float(word["end"]) for word in overlapping
        if float(word["start"]) < end < float(word["end"])
    ]
    if crossing_start:
        start = min(crossing_start)
    if crossing_end:
        end = max(crossing_end)

    start = max(clip_start, start)
    end = min(clip_end, end)
    if end - start <= 0:
        return None
    return {
        "start": round(start, 3),
        "end": round(end, 3),
        "offset_start": round(start - clip_start, 3),
        "offset_end": round(end - clip_start, 3),
        "score": round(best_score, 4),
    }


def select_hook_from_cached_signals(
    video_path,
    project_root,
    clip_start: float,
    clip_end: float,
    words: list[dict[str, Any]] | None,
    cfg: dict,
    duration: float = DEFAULT_HOOK_DURATION,
) -> dict[str, float] | None:
    """Fallback for dashboard jobs analyzed before hook windows were stored.

    This intentionally reads cache files only; rendering must not unexpectedly
    rerun expensive whole-video analysis.
    """
    from pathlib import Path

    from .config import get_signal_weights
    from .picker import combine_signals
    from .utils import file_hash, load_cached_npy, probe_duration

    video_path = Path(video_path)
    cache = Path(project_root) / "cache"
    if not video_path.is_file() or not cache.is_dir():
        return None
    digest = file_hash(video_path)
    signals = {}
    audio = load_cached_npy(cache / f"{digest}_audio.npy")
    if audio is not None:
        signals["audio"] = audio
    visual_cfg = cfg.get("signals", {}).get("visual", {})
    visual_suffix = "_visual_hud.npy" if visual_cfg.get("hud_check", False) else "_visual.npy"
    visual = load_cached_npy(cache / f"{digest}{visual_suffix}")
    if visual is not None:
        signals["visual"] = visual
    if not signals:
        return None
    weights = get_signal_weights(cfg, set(signals))
    combined = combine_signals(signals, weights, probe_duration(video_path))
    return select_hook_segment(clip_start, clip_end, combined, words, duration=duration)
