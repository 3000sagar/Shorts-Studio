"""
Core moment-picking engine.

Combines all signals, picks peaks with separation constraints,
snaps to word boundaries, validates hooks, generates preview strips.
"""
from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from .utils import STEP, fmt_time, percentile_norm, smooth, probe_duration
from .config import get_signal_weights
from .boundary import (
    snap_start, snap_end, snap_end_to_context, sentence_context_start,
    find_silence_gaps, detect_hook_evidence,
)
from .hooks import select_hook_segment

logger = logging.getLogger("shorts")

_CATEGORY_SIGNAL_WEIGHTS = {
    "reaction": {"transcript": 0.40, "audio": 0.35, "visual": 0.20, "chat_rate": 0.05},
    "standup": {"transcript": 0.50, "audio": 0.30, "visual": 0.15, "chat_rate": 0.05},
    "podcast": {"transcript": 0.45, "audio": 0.35, "visual": 0.15, "chat_rate": 0.05},
    "talking_head": {"transcript": 0.50, "audio": 0.30, "visual": 0.15, "chat_rate": 0.05},
    "tutorial": {"transcript": 0.50, "audio": 0.30, "visual": 0.15, "chat_rate": 0.05},
    "sports": {"visual": 0.45, "audio": 0.35, "transcript": 0.15, "chat_rate": 0.05},
    "vlog": {"visual": 0.35, "audio": 0.30, "transcript": 0.25, "chat_rate": 0.10},
    "animation_other": {"visual": 0.40, "audio": 0.30, "transcript": 0.25, "chat_rate": 0.05},
}


def apply_category_signal_weights(candidates: list[dict], category: str) -> list[dict]:
    """Blend a modest category-specific signal score into generic moment ranking."""
    weights = _CATEGORY_SIGNAL_WEIGHTS.get(category)
    if not weights:
        return candidates
    for candidate in candidates:
        scores = candidate.get("signal_scores") or {}
        active = {key: weight for key, weight in weights.items() if key in scores}
        weight_sum = sum(active.values())
        if weight_sum <= 0:
            continue
        category_score = sum(float(scores[key]) * weight for key, weight in active.items()) / weight_sum
        candidate["category_score"] = round(category_score, 4)
        candidate["category_score_note"] = f"Category-aware signal mix for {category}"
        candidate["total_score"] = round(
            0.75 * float(candidate.get("total_score", 0)) + 0.25 * category_score, 4,
        )
    candidates.sort(key=lambda item: item.get("total_score", 0), reverse=True)
    for rank, candidate in enumerate(candidates, 1):
        candidate["rank"] = rank
    return candidates


def combine_signals(
    signals: dict[str, np.ndarray],
    weights: dict[str, float],
    duration: float,
) -> np.ndarray:
    """
    Combine multiple signal arrays with given weights.
    All signals are assumed to be normalised [0, 1].
    Arrays may differ in length — trim to shortest.
    """
    if not signals:
        return np.zeros(0)

    # Find common length
    n = min(len(arr) for arr in signals.values())
    n = min(n, int(duration / STEP) + 1)

    combined = np.zeros(n, dtype=np.float64)
    for name, arr in signals.items():
        w = weights.get(name, 0)
        combined += w * arr[:n]

    return combined.astype(np.float32)


def pick_peaks(
    score: np.ndarray,
    duration: float,
    cfg: dict,
) -> list[dict]:
    """
    Greedy peak picking with minimum separation.
    Returns list of raw peak dicts: {peak_bin, peak_time, peak_score}.
    """
    picking_cfg = cfg.get("picking", {})
    cutting_cfg = cfg.get("cutting", {})

    edge_ignore = float(picking_cfg.get("edge_ignore", 15))
    min_score = float(picking_cfg.get("min_score", 0.3))
    top_n = int(picking_cfg.get("top_n", 10))
    min_sep = float(cutting_cfg.get("min_separation", 45))

    work = score.copy()
    edge_bins = int(edge_ignore / STEP)
    sep_bins = int(min_sep / STEP)

    # Mask edges
    work[:edge_bins] = -np.inf
    if edge_bins > 0:
        work[-edge_bins:] = -np.inf

    peaks: list[dict] = []
    while len(peaks) < top_n * 2:  # Pick extra, we'll filter later
        i = int(np.argmax(work))
        if not np.isfinite(work[i]) or work[i] < min_score:
            break

        peaks.append({
            "peak_bin": i,
            "peak_time": i * STEP,
            "peak_score": float(work[i]),
        })

        # Suppress neighbourhood
        lo = max(0, i - sep_bins)
        hi = min(len(work), i + sep_bins + 1)
        work[lo:hi] = -np.inf

    return peaks


def build_candidates(
    peaks: list[dict],
    score: np.ndarray,
    signals: dict[str, np.ndarray],
    words: list[dict[str, Any]],
    audio_rms: np.ndarray | None,
    duration: float,
    cfg: dict,
) -> list[dict]:
    """
    Turn raw peaks into full candidate clips with boundary snapping,
    hook checking, and transcript snippets.
    """
    cutting_cfg = cfg.get("cutting", {})
    picking_cfg = cfg.get("picking", {})

    min_dur = float(cutting_cfg.get("min_duration", 15))
    max_dur = float(cutting_cfg.get("max_duration", 59))
    target_min = float(cutting_cfg.get("target_min", 20))
    target_max = float(cutting_cfg.get("target_max", 45))
    setup_range = cutting_cfg.get("setup_before_peak", [5, 12])
    tail_range = cutting_cfg.get("tail_after_payoff", [1, 2])
    end_lookahead = float(cutting_cfg.get("sentence_end_lookahead", 8.0))
    start_context = float(cutting_cfg.get("sentence_start_lookback", 5.0))
    hook_window = float(cutting_cfg.get("hook_window", 2.0))
    dead_air_thresh = float(cutting_cfg.get("dead_air_threshold", 0.02))
    visual_hook_threshold = float(cutting_cfg.get("visual_hook_threshold", 0.70))
    hook_teaser_duration = float(cutting_cfg.get("hook_teaser_duration", 2.5))
    top_n = int(picking_cfg.get("top_n", 10))

    setup_min, setup_max = float(setup_range[0]), float(setup_range[1])
    tail_min, tail_max = float(tail_range[0]), float(tail_range[1])

    # Precompute silence gaps
    silence_gaps = []
    if audio_rms is not None and len(audio_rms) > 0:
        silence_gaps = find_silence_gaps(audio_rms, dead_air_thresh)

    candidates: list[dict] = []

    for peak in peaks:
        pk_time = peak["peak_time"]
        pk_score = peak["peak_score"]

        # Initial window: setup before peak, tail after
        # Use the signal to find where the "action" extends
        pk_bin = peak["peak_bin"]
        n_bins = len(score)

        # Grow window while score stays above 40% of peak
        thresh = pk_score * 0.4
        lo = hi = pk_bin
        while lo > 0 and score[lo - 1] > thresh and (pk_bin - lo) * STEP < setup_max:
            lo -= 1
        while hi < n_bins - 1 and score[hi + 1] > thresh and (hi - pk_bin) * STEP < target_max * 0.4:
            hi += 1

        # Raw boundaries
        raw_start = max(0, lo * STEP - setup_min)
        raw_end = min(duration, hi * STEP + tail_min)

        # Ensure at least setup_min before peak
        if pk_time - raw_start < setup_min:
            raw_start = max(0, pk_time - setup_min)

        # Snap to word boundaries
        snapped_start = snap_start(raw_start, words, silence_gaps, max_shift=3.0)
        snapped_start = sentence_context_start(snapped_start, words, max_shift=start_context)
        max_end = min(duration, snapped_start + max_dur)
        min_end = min(max_end, max(snapped_start + min_dur, pk_time + tail_min, raw_end - 0.35))
        snapped_end, ending_reason = snap_end_to_context(
            raw_end, words, silence_gaps, min_end=min_end, max_end=max_end,
            lookahead=end_lookahead,
        )

        # Enforce duration constraints
        clip_dur = snapped_end - snapped_start
        if clip_dur < min_dur:
            # Extend symmetrically
            extra = min_dur - clip_dur
            snapped_start = max(0, snapped_start - extra * 0.6)
            snapped_end = min(duration, snapped_end + extra * 0.4)
            clip_dur = snapped_end - snapped_start

        if clip_dur > max_dur:
            # Centre on peak within max_dur
            snapped_start = max(0, pk_time - max_dur * 0.5)
            snapped_start = snap_start(snapped_start, words, silence_gaps, max_shift=2.0)
            snapped_start = sentence_context_start(snapped_start, words, max_shift=start_context)
            max_end = min(duration, snapped_start + max_dur)
            min_end = min(max_end, max(snapped_start + min_dur, pk_time + tail_min,
                                       min(raw_end, max_end) - 0.35))
            # Re-select an ending that fits the duration cap.
            snapped_end, ending_reason = snap_end_to_context(
                min(raw_end, max_end), words, silence_gaps, min_end=min_end,
                max_end=max_end, lookahead=end_lookahead,
            )
            clip_dur = snapped_end - snapped_start

        # Final clamp
        clip_dur = snapped_end - snapped_start
        if clip_dur < min_dur or clip_dur > max_dur:
            # Hard clamp
            if clip_dur < min_dur:
                snapped_end = snapped_start + min_dur
                ending_reason = "minimum duration"
            elif clip_dur > max_dur:
                snapped_end = snapped_start + max_dur
                ending_reason = "duration limit"
            clip_dur = snapped_end - snapped_start

        # Check for overlaps with existing candidates
        overlaps = False
        for c in candidates:
            if snapped_start < c["end"] and snapped_end > c["start"]:
                overlaps = True
                break
        if overlaps:
            continue

        # Check speech, audio, and visual motion in the opening hook window.
        visual_signal = signals.get("visual")
        hook_evidence = detect_hook_evidence(
            snapped_start, words, audio_rms, hook_window, dead_air_thresh,
            visual_signal, visual_hook_threshold,
        )
        has_hook = hook_evidence is not None

        # If no hook, try shifting start to find speech/action
        if not has_hook and words:
            # Find first word after snapped_start
            future_words = [w for w in words if w["start"] >= snapped_start and w["start"] < pk_time]
            if future_words:
                new_start = max(0, future_words[0]["start"] - 0.3)
                if pk_time - new_start >= setup_min and snapped_end - new_start >= min_dur:
                    snapped_start = new_start
                    has_hook = True
                    hook_evidence = "speech"

        # Get transcript snippet
        snippet_words = [
            w for w in words
            if w["start"] >= snapped_start and w["end"] <= snapped_end
        ]
        snippet = " ".join(w["word"] for w in snippet_words[:60])
        hook_segment = select_hook_segment(
            snapped_start, snapped_end, score, snippet_words,
            duration=hook_teaser_duration,
        )

        # Per-signal scores
        bin_start = max(0, int(snapped_start / STEP))
        bin_end = min(n_bins, int(snapped_end / STEP))
        signal_scores = {}
        for name, sig in signals.items():
            if bin_start < len(sig) and bin_end <= len(sig):
                signal_scores[name] = round(float(sig[bin_start:bin_end].mean()), 4)

        opening_visual_score = 0.0
        if visual_signal is not None:
            visual_start_bin = max(0, int(snapped_start / STEP))
            visual_end_bin = min(len(visual_signal), int((snapped_start + hook_window) / STEP))
            if visual_start_bin < visual_end_bin:
                opening_visual_score = round(float(np.max(
                    visual_signal[visual_start_bin:visual_end_bin]
                )), 4)

        clip_dur = round(snapped_end - snapped_start, 2)
        candidates.append({
            "start": round(snapped_start, 2),
            "end": round(snapped_end, 2),
            "length": clip_dur,
            "timestamp": f"{fmt_time(snapped_start)} - {fmt_time(snapped_end)}",
            "total_score": round(float(pk_score), 4),
            "signal_scores": signal_scores,
            "has_hook": has_hook,
            "hook_evidence": hook_evidence or "none",
            "opening_visual_score": opening_visual_score,
            "hook_segment": hook_segment,
            "ending_reason": ending_reason,
            "transcript_snippet": snippet[:300] if snippet else "(no speech)",
            # Keep the original ASR word timings so the renderer can caption
            # speech at the real times instead of spreading text evenly.
            "words": snippet_words,
            "reason": _build_reason(signal_scores, has_hook, hook_evidence),
        })

        if len(candidates) >= top_n * 2:
            break

    # Sort by total score, take top_n
    candidates.sort(key=lambda c: c["total_score"], reverse=True)
    candidates = candidates[:top_n]
    for rank, c in enumerate(candidates, 1):
        c["rank"] = rank

    return candidates


def _build_reason(signal_scores: dict[str, float], has_hook: bool,
                  hook_evidence: str | None = None) -> str:
    """Generate a human-readable reason from signal scores."""
    parts = []
    for name, val in sorted(signal_scores.items(), key=lambda x: x[1], reverse=True):
        if val > 0.5:
            parts.append(f"high {name} ({val:.2f})")
        elif val > 0.3:
            parts.append(f"moderate {name} ({val:.2f})")

    if has_hook:
        parts.append(f"opening {hook_evidence or 'activity'} detected")
    else:
        parts.append("weak hook - may need review")

    return "; ".join(parts) if parts else "baseline moment"


def generate_preview_strip(
    video_path: Path,
    start: float,
    end: float,
    n_frames: int,
    output_path: Path,
) -> bool:
    """
    Generate a horizontal strip of N evenly-spaced frames from the clip.
    Returns True on success.
    """
    duration = end - start
    if duration <= 0 or n_frames < 1:
        return False

    # Calculate timestamps for each frame
    timestamps = [start + i * duration / (n_frames - 1) for i in range(n_frames)] if n_frames > 1 else [start]

    # Build ffmpeg filter to extract frames and tile them
    thumb_w, thumb_h = 320, 180
    inputs = []
    filter_parts = []
    for i, ts in enumerate(timestamps):
        inputs.extend(["-ss", f"{ts:.2f}", "-i", str(video_path)])
        filter_parts.append(f"[{i}:v]scale={thumb_w}:{thumb_h},setpts=PTS-STARTPTS[t{i}]")

    tile_inputs = "".join(f"[t{i}]" for i in range(n_frames))
    filter_parts.append(f"{tile_inputs}hstack=inputs={n_frames}")

    filter_str = ";".join(filter_parts)
    cmd = ["ffmpeg", "-v", "error", "-y"]
    cmd.extend(inputs)
    cmd.extend(["-filter_complex", filter_str, "-frames:v", "1", str(output_path)])

    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60
        )
        if result.returncode != 0:
            error = next((line.strip() for line in result.stderr.splitlines() if line.strip()), "unknown ffmpeg error")
            logger.warning(f"Preview strip generation failed: {error[:500]}")
            return False
        return True
    except subprocess.TimeoutExpired:
        logger.warning("Preview strip generation timed out")
        return False
