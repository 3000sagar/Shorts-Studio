"""
Word-boundary snapping.

Ensures clip edges never cut mid-word or mid-sentence.
Snaps to the nearest silence gap or word boundary.
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np

from .utils import STEP

logger = logging.getLogger("shorts")


def find_silence_gaps(
    rms_or_pcm: np.ndarray,
    threshold: float = 0.02,
    min_gap: float = 0.1,
) -> list[tuple[float, float]]:
    """
    Find silence gaps in an RMS signal.
    Returns list of (start_time, end_time) for each gap.
    """
    is_silent = rms_or_pcm < threshold
    gaps: list[tuple[float, float]] = []
    in_gap = False
    gap_start = 0.0

    for i, silent in enumerate(is_silent):
        t = i * STEP
        if silent and not in_gap:
            gap_start = t
            in_gap = True
        elif not silent and in_gap:
            gap_end = t
            if gap_end - gap_start >= min_gap:
                gaps.append((gap_start, gap_end))
            in_gap = False

    if in_gap:
        gaps.append((gap_start, len(is_silent) * STEP))

    return gaps


def snap_to_word_boundary(
    target_time: float,
    words: list[dict[str, Any]],
    direction: str = "nearest",
    max_shift: float = 3.0,
) -> float:
    """
    Snap a time to the nearest word boundary (start or end of a word).
    
    direction: "before" (snap to end of a preceding word gap),
               "after" (snap to start of a following word),
               "nearest" (whichever is closer)
    max_shift: maximum seconds to shift from target.
    
    Returns adjusted time.
    """
    if not words:
        return target_time

    best_time = target_time
    best_dist = max_shift + 1

    for i, w in enumerate(words):
        # Word gap: between end of word[i] and start of word[i+1]
        gap_start = w["end"]
        gap_end = words[i + 1]["start"] if i + 1 < len(words) else w["end"] + 0.5

        # Mid-gap point
        mid = (gap_start + gap_end) / 2.0

        if direction == "before":
            # For clip start: prefer the start of a word (or gap before it)
            # We want to snap to the start of a word
            cand = w["start"]
            dist = abs(cand - target_time)
            if dist < best_dist and cand <= target_time + max_shift:
                best_dist = dist
                best_time = cand

        elif direction == "after":
            # For clip end: prefer the end of a word (after payoff)
            cand = w["end"]
            dist = abs(cand - target_time)
            if dist < best_dist and cand >= target_time - max_shift:
                best_dist = dist
                best_time = cand

        else:  # nearest
            for cand in (w["start"], w["end"]):
                dist = abs(cand - target_time)
                if dist < best_dist:
                    best_dist = dist
                    best_time = cand

    return best_time


def snap_start(
    target_start: float,
    words: list[dict[str, Any]],
    silence_gaps: list[tuple[float, float]],
    max_shift: float = 3.0,
) -> float:
    """
    Snap clip start to a good boundary:
    1. Try to start at the beginning of a spoken sentence/word
    2. Never start mid-word
    3. Never start in dead air (prefer just before speech starts)
    """
    if not words:
        # No transcript — snap to nearest silence gap edge
        return _snap_to_gap_edge(target_start, silence_gaps, "start", max_shift)

    # Find words near the target start
    nearby = [w for w in words if abs(w["start"] - target_start) <= max_shift]
    if not nearby:
        return target_start

    # Prefer starting at the beginning of a sentence/phrase
    # Pick the word whose start is closest to target but not too far before
    best = target_start
    best_score = float("inf")

    for w in nearby:
        # Prefer starting at word start, slightly before the target
        cand = w["start"]
        dist = abs(cand - target_start)
        # Small penalty for going earlier (we want setup before the peak)
        penalty = 0 if cand <= target_start else dist * 0.5
        score = dist + penalty

        if score < best_score:
            best_score = score
            best = cand

    return best


def snap_end(
    target_end: float,
    words: list[dict[str, Any]],
    silence_gaps: list[tuple[float, float]],
    max_shift: float = 3.0,
) -> float:
    """
    Snap clip end to a good boundary:
    1. End after a word completes, never mid-word
    2. Prefer ending at the end of a sentence or during a pause
    """
    if not words:
        return _snap_to_gap_edge(target_end, silence_gaps, "end", max_shift)

    nearby = [w for w in words if abs(w["end"] - target_end) <= max_shift]
    if not nearby:
        return target_end

    best = target_end
    best_score = float("inf")

    for w in nearby:
        cand = w["end"]
        dist = abs(cand - target_end)
        # Prefer ending slightly after target
        penalty = 0 if cand >= target_end else dist * 0.5
        score = dist + penalty

        if score < best_score:
            best_score = score
            best = cand

    # Add a small pad after the last word (0.3s)
    return best + 0.3


def _snap_to_gap_edge(
    target: float,
    silence_gaps: list[tuple[float, float]],
    edge: str,
    max_shift: float,
) -> float:
    """Snap to the nearest silence gap edge."""
    if not silence_gaps:
        return target

    best = target
    best_dist = max_shift + 1

    for gap_start, gap_end in silence_gaps:
        if edge == "start":
            # Snap to end of silence (just before speech resumes)
            cand = gap_end
        else:
            # Snap to start of silence (just after speech ends)
            cand = gap_start

        dist = abs(cand - target)
        if dist < best_dist:
            best_dist = dist
            best = cand

    return best


def check_hook(
    clip_start: float,
    words: list[dict[str, Any]],
    audio_rms: np.ndarray | None,
    hook_window: float = 2.0,
    dead_air_thresh: float = 0.02,
) -> bool:
    """
    Check if the first `hook_window` seconds of a clip have action/speech.
    Returns True if there's a hook (speech or audio activity).
    """
    hook_end = clip_start + hook_window

    # Check for speech in hook window
    has_speech = any(
        w["start"] < hook_end and w["end"] > clip_start
        for w in words
    ) if words else False

    if has_speech:
        return True

    # Check for audio activity in hook window
    if audio_rms is not None:
        bin_start = int(clip_start / STEP)
        bin_end = int(hook_end / STEP)
        if bin_start < len(audio_rms) and bin_end <= len(audio_rms):
            hook_rms = audio_rms[bin_start:bin_end]
            if hook_rms.mean() > dead_air_thresh * 3:
                return True

    return False
