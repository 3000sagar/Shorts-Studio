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
_SENTENCE_END_MARKS = (".", "!", "?", "।", "॥", "…")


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


def sentence_context_start(
    target_start: float,
    words: list[dict[str, Any]],
    max_shift: float = 5.0,
    pause_threshold: float = 0.65,
) -> float:
    """Move a cut back to the nearby start of a thought when possible."""
    if not words:
        return target_start
    ordered = sorted(words, key=lambda word: float(word.get("start", 0.0)))
    starts: list[float] = []
    if ordered and float(ordered[0]["start"]) <= 0.02:
        # Only treat the transcript's first token as a true start when it is
        # also the beginning of the source. Padded render transcripts may
        # begin mid-thought and must not pull the clip to that edge.
        starts.append(float(ordered[0]["start"]))
    for index, word in enumerate(ordered[:-1]):
        next_word = ordered[index + 1]
        text = str(word.get("word", word.get("text", ""))).rstrip('"”’)]}')
        gap = float(next_word["start"]) - float(word["end"])
        if text.endswith(_SENTENCE_END_MARKS) or gap >= pause_threshold:
            starts.append(float(next_word["start"]))
    eligible = [start for start in starts if start <= target_start and target_start - start <= max_shift]
    return max(eligible) if eligible else target_start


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


def snap_end_to_context(
    target_end: float,
    words: list[dict[str, Any]],
    silence_gaps: list[tuple[float, float]],
    min_end: float,
    max_end: float,
    lookahead: float = 8.0,
    pause_threshold: float = 0.65,
    pad: float = 0.3,
) -> tuple[float, str]:
    """Prefer a complete spoken thought, then a natural pause, then a word edge."""
    if not words:
        boundary = snap_end(target_end, words, silence_gaps)
        return min(max_end, max(min_end, boundary)), "audio boundary"

    ordered = sorted(words, key=lambda word: float(word.get("start", 0.0)))
    sentence_ends: list[float] = []
    pause_ends: list[float] = []
    for index, word in enumerate(ordered):
        word_end = float(word["end"])
        text = str(word.get("word", word.get("text", ""))).rstrip('"”’)]}')
        if text.endswith(_SENTENCE_END_MARKS):
            sentence_ends.append(word_end)
        if index + 1 < len(ordered):
            gap = float(ordered[index + 1]["start"]) - word_end
            if gap >= pause_threshold:
                pause_ends.append(word_end)

    search_end = min(max_end, target_end + lookahead)
    sentence = next((time for time in sentence_ends if min_end <= time <= search_end), None)
    if sentence is not None:
        return min(max_end, sentence + pad), "complete sentence"

    # A short conversational pause is a better cut than an arbitrary word
    # when the ASR did not mark sentence punctuation.
    pause_limit = min(search_end, target_end + min(lookahead, 4.0))
    pause = next((time for time in pause_ends if min_end <= time <= pause_limit), None)
    if pause is not None:
        return min(max_end, pause + pad), "natural pause"

    # If the spoken thought runs too long, finish at the last whole word before
    # the duration cap while keeping the payoff inside the clip.
    safe_words = [word for word in ordered
                  if min_end <= float(word["end"]) <= max_end - pad]
    if safe_words:
        return min(max_end, float(safe_words[-1]["end"]) + pad), "word boundary"
    return min(max_end, max(min_end, target_end)), "duration limit"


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


def detect_hook_evidence(
    clip_start: float,
    words: list[dict[str, Any]],
    audio_rms: np.ndarray | None,
    hook_window: float = 2.0,
    dead_air_thresh: float = 0.02,
    visual_signal: np.ndarray | None = None,
    visual_threshold: float = 0.70,
) -> str | None:
    """
    Identify speech, audio activity, or a visual-motion burst in the first
    `hook_window` seconds. Motion supports a hook; it does not prove interest.
    """
    hook_end = clip_start + hook_window

    # Check for speech in hook window
    has_speech = any(
        w["start"] < hook_end and w["end"] > clip_start
        for w in words
    ) if words else False

    if has_speech:
        return "speech"

    # Check for audio activity in hook window
    if audio_rms is not None:
        bin_start = int(clip_start / STEP)
        bin_end = int(hook_end / STEP)
        if bin_start < len(audio_rms) and bin_end <= len(audio_rms):
            hook_rms = audio_rms[bin_start:bin_end]
            if hook_rms.mean() > dead_air_thresh * 3:
                return "audio"

    if visual_signal is not None:
        bin_start = max(0, int(clip_start / STEP))
        bin_end = min(len(visual_signal), int(hook_end / STEP))
        if bin_start < bin_end and float(np.max(visual_signal[bin_start:bin_end])) >= visual_threshold:
            return "visual motion"
    return None


def check_hook(
    clip_start: float,
    words: list[dict[str, Any]],
    audio_rms: np.ndarray | None,
    hook_window: float = 2.0,
    dead_air_thresh: float = 0.02,
    visual_signal: np.ndarray | None = None,
    visual_threshold: float = 0.70,
) -> bool:
    """Boolean compatibility wrapper for the opening-hook evidence check."""
    return detect_hook_evidence(
        clip_start, words, audio_rms, hook_window, dead_air_thresh,
        visual_signal, visual_threshold,
    ) is not None
