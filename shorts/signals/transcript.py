"""
Signal 4: Transcript analysis via local faster-whisper.

Exclamations, hype/reaction words, speech-rate bursts, laughter detection.
Word-level timestamps are used both as a signal and for boundary snapping.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import numpy as np

from ..utils import STEP, percentile_norm, smooth, cache_dir, file_hash, load_cached, save_cache

logger = logging.getLogger("shorts")


def transcribe(
    video_path: Path,
    whisper_model: str,
    whisper_device: str,
    project_root: Path,
) -> list[dict[str, Any]]:
    """
    Transcribe video using faster-whisper, return list of word dicts:
    [{word, start, end, probability}, ...]
    
    Results are cached per video.
    """
    cdir = cache_dir(project_root)
    fh = file_hash(video_path)
    cache_path = cdir / f"{fh}_transcript.json"

    cached = load_cached(cache_path)
    if cached is not None:
        logger.info(f"Using cached transcript ({len(cached)} words)")
        return cached

    logger.info(f"Transcribing with faster-whisper (model={whisper_model}, device={whisper_device})...")

    try:
        from faster_whisper import WhisperModel
    except ImportError:
        logger.warning("faster-whisper not installed — transcript signal unavailable")
        return []

    device = whisper_device if whisper_device != "auto" else "cpu"
    compute_type = "int8" if device == "cpu" else "float16"

    try:
        model = WhisperModel(whisper_model, device=device, compute_type=compute_type)
    except Exception as e:
        logger.warning(f"Failed to load Whisper model: {e}")
        return []

    try:
        segments, info = model.transcribe(
            str(video_path),
            beam_size=5,
            word_timestamps=True,
            vad_filter=True,
        )
        logger.info(f"Detected language: {info.language} (prob={info.language_probability:.2f})")
    except Exception as e:
        logger.warning(f"Direct file transcription failed ({e}), trying ffmpeg PCM fallback...")
        try:
            from .audio import _extract_pcm
            pcm = _extract_pcm(video_path)
            if len(pcm) > 0:
                segments, info = model.transcribe(
                    pcm,
                    beam_size=5,
                    word_timestamps=True,
                    vad_filter=True,
                )
                logger.info(f"Detected language (PCM): {info.language} (prob={info.language_probability:.2f})")
            else:
                return []
        except Exception as e2:
            logger.warning(f"Transcription failed: {e2}")
            return []

    words: list[dict[str, Any]] = []
    for segment in segments:
        if segment.words:
            for w in segment.words:
                words.append({
                    "word": w.word.strip(),
                    "start": round(w.start, 3),
                    "end": round(w.end, 3),
                    "probability": round(w.probability, 3),
                })

    logger.info(f"Transcribed {len(words)} words")
    save_cache(cache_path, words)
    return words


def _build_hype_pattern(hype_words: list[str]) -> re.Pattern:
    """Build a regex pattern from hype word list."""
    escaped = [re.escape(w.lower()) for w in hype_words]
    return re.compile(r"\b(" + "|".join(escaped) + r")\b", re.IGNORECASE)


def extract_transcript_signal(
    words: list[dict],
    duration: float,
    cfg: dict,
) -> np.ndarray | None:
    """
    Multi-component transcript signal:
    - Exclamation density
    - Hype/reaction word density
    - Speech-rate bursts
    - Laughter-like patterns (haha, lol in speech, repeated short sounds)
    
    Returns normalised per-bin signal, or None if no words.
    """
    if not words:
        return None

    trans_cfg = cfg.get("signals", {}).get("transcript", {})
    hype_words = trans_cfg.get("hype_words", [])
    excl_boost = float(trans_cfg.get("exclamation_boost", 1.5))
    speech_rate_window = float(trans_cfg.get("speech_rate_window", 5.0))

    n_bins = int(duration / STEP) + 1
    hype_signal = np.zeros(n_bins, dtype=np.float32)
    excl_signal = np.zeros(n_bins, dtype=np.float32)
    speech_rate = np.zeros(n_bins, dtype=np.float32)
    laugh_signal = np.zeros(n_bins, dtype=np.float32)

    hype_re = _build_hype_pattern(hype_words) if hype_words else None

    # Laughter patterns
    laugh_re = re.compile(
        r"\b(ha\s*ha|haha|heh|lol|lmao|rofl|hehe)\b",
        re.IGNORECASE,
    )

    for w in words:
        idx = int(w["start"] / STEP)
        if idx < 0 or idx >= n_bins:
            continue

        word_text = w["word"]

        # Speech rate: count words per bin
        speech_rate[idx] += 1

        # Exclamations (words ending with ! or ALL CAPS short words)
        if word_text.endswith("!") or (word_text.isupper() and len(word_text) > 1):
            excl_signal[idx] += excl_boost

        # Hype words
        if hype_re and hype_re.search(word_text):
            hype_signal[idx] += 1.0

        # Laughter
        if laugh_re.search(word_text):
            laugh_signal[idx] += 1.0

    # Smooth each component
    hype_sm = smooth(hype_signal, 5.0)
    excl_sm = smooth(excl_signal, 5.0)

    # Speech rate: normalise to detect bursts (fast talking = excitement)
    sr_sm = smooth(speech_rate, speech_rate_window)
    # Compare to rolling baseline to find bursts
    sr_baseline = smooth(speech_rate, 30.0)
    sr_burst = np.maximum(sr_sm - sr_baseline, 0)

    laugh_sm = smooth(laugh_signal, 5.0)

    # Normalise each component
    components = []
    weights = []
    for arr, w in [
        (hype_sm, 0.35),
        (excl_sm, 0.25),
        (sr_burst, 0.25),
        (laugh_sm, 0.15),
    ]:
        if arr.max() > 1e-9:
            components.append(percentile_norm(arr))
            weights.append(w)

    if not components:
        return None

    # Renormalise weights
    total_w = sum(weights)
    combined = sum(c * (w / total_w) for c, w in zip(components, weights))
    result = combined.astype(np.float32)

    logger.info(f"Transcript signal extracted: {n_bins} bins, peak={result.max():.3f}")
    return result
