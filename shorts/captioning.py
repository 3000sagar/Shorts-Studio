"""Per-clip speech recognition and word timing for reliable captions."""
from __future__ import annotations

import json
import logging
import os
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any

from .cuda_runtime import configure_cuda_dll_path

LOG = logging.getLogger("shorts")
_MODEL_LOCK = threading.Lock()
_MODELS: dict[tuple[str, str], Any] = {}


def _device_order() -> list[str]:
    requested = os.environ.get("CAPTION_WHISPER_DEVICE", "auto").lower()
    cuda_dll_dir = None if requested == "cpu" else configure_cuda_dll_path()
    if cuda_dll_dir:
        LOG.info("CUDA runtime DLLs are ready from %s", cuda_dll_dir)
    if requested in ("cpu", "cuda"):
        return [requested, "cpu"] if requested == "cuda" else ["cpu"]
    try:
        import ctranslate2
        if ctranslate2.get_cuda_device_count() > 0:
            return ["cuda", "cpu"]
    except (ImportError, RuntimeError):
        pass
    return ["cpu"]


def _model(model_name: str, device: str):
    key = (model_name, device)
    with _MODEL_LOCK:
        if key not in _MODELS:
            if device == "cuda":
                configure_cuda_dll_path()
            from faster_whisper import WhisperModel
            # Large caption models can nearly fill a 4 GB GPU in FP16. Mixed
            # INT8/FP16 keeps inference on CUDA with substantially lower VRAM.
            compute_type = "int8_float16" if device == "cuda" else "int8"
            LOG.info("Loading %s caption model on %s (%s)", model_name, device, compute_type)
            _MODELS[key] = WhisperModel(model_name, device=device, compute_type=compute_type)
        return _MODELS[key]


def _transcribe_once(audio_path: Path, model_name: str, device: str, language: str | None) -> list[dict]:
    model = _model(model_name, device)
    segments, _ = model.transcribe(
        str(audio_path),
        language=language,
        beam_size=5,
        temperature=0,
        word_timestamps=True,
        vad_filter=True,
        condition_on_previous_text=False,
        initial_prompt=(
            "Hindi gaming livestream speech. Transcribe the words exactly as spoken, "
            "including Hindi phrases and English game terms."
        ) if language == "hi" else None,
    )
    result: list[dict] = []
    for segment in segments:
        segment_words = getattr(segment, "words", None) or []
        if segment_words:
            for word in segment_words:
                text = str(word.word).strip()
                if text:
                    result.append({
                        "word": text,
                        "start": float(word.start),
                        "end": float(word.end),
                        "probability": float(getattr(word, "probability", 1.0)),
                    })
        else:
            # Keep the recognized phrase if a backend omitted word timestamps.
            phrase_words = str(segment.text).strip().split()
            if phrase_words:
                span = max(0.1, float(segment.end) - float(segment.start))
                step = span / len(phrase_words)
                result.extend({
                    "word": text,
                    "start": float(segment.start) + i * step,
                    "end": float(segment.start) + (i + 1) * step,
                    "probability": 1.0,
                } for i, text in enumerate(phrase_words))
    return result


def transcribe_clip_words(
    video_path: Path,
    start: float,
    duration: float,
    candidate_text: str,
    cache_path: Path,
) -> list[dict]:
    """Transcribe a short plus surrounding speech and cache absolute timings."""
    model_name = os.environ.get("CAPTION_WHISPER_MODEL", "large-v3")
    language = "hi" if any("\u0900" <= ch <= "\u097f" for ch in candidate_text) else None
    source = video_path.resolve()
    context_before, context_after = 5.0, 8.0
    audio_start = max(0.0, start - context_before)
    clip_offset = start - audio_start
    audio_end = audio_start + duration + clip_offset + context_after
    metadata = {
        "model": model_name,
        "source": str(source),
        "source_size": source.stat().st_size,
        "source_mtime_ns": source.stat().st_mtime_ns,
        "start": round(start, 3),
        "duration": round(duration, 3),
        "context_before": context_before,
        "context_after": context_after,
        "audio_start": round(audio_start, 3),
        "audio_end": round(audio_end, 3),
        "language": language,
    }
    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            old_metadata = cached.get("metadata", {})
            same_source_model = all(
                old_metadata.get(key) == metadata.get(key)
                for key in ("model", "source", "source_size", "source_mtime_ns", "language",
                            "context_before", "context_after")
            )
            covers_current_cut = (
                float(old_metadata.get("audio_start", float("inf"))) <= start
                and float(old_metadata.get("audio_end", float("-inf"))) >= start + duration
            )
            if same_source_model and covers_current_cut and isinstance(cached.get("words"), list):
                LOG.info("Reusing aligned captions for %s", cache_path.name)
                return cached["words"]
        except (OSError, ValueError, TypeError):
            pass

    with tempfile.TemporaryDirectory(prefix="caption_audio_", dir=cache_path.parent) as temp_dir:
        audio_path = Path(temp_dir) / "clip.wav"
        command = [
            "ffmpeg", "-y", "-v", "error", "-ss", f"{audio_start:.3f}",
            "-i", str(source), "-t", f"{duration + clip_offset + context_after:.3f}",
            "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(audio_path),
        ]
        extracted = subprocess.run(command, capture_output=True, text=True, encoding="utf-8",
                                   errors="replace", timeout=240)
        if extracted.returncode != 0 or not audio_path.exists() or audio_path.stat().st_size == 0:
            detail = extracted.stderr.strip()[-800:] or "FFmpeg produced no caption audio."
            raise RuntimeError(f"Could not prepare audio for accurate captions: {detail}")

        last_error: Exception | None = None
        for device in _device_order():
            try:
                LOG.info("Transcribing and aligning captions for %s with %s (%s)",
                         cache_path.stem, model_name, device)
                clip_words = _transcribe_once(audio_path, model_name, device, language)
                break
            except Exception as exc:
                last_error = exc
                _MODELS.pop((model_name, device), None)
                if device != "cpu" and "cpu" in _device_order():
                    LOG.warning("Caption model failed on %s; retrying on CPU: %s", device, exc)
                    continue
                raise RuntimeError(f"Caption transcription failed with {model_name}: {exc}") from exc
        else:
            raise RuntimeError(f"Caption transcription failed: {last_error}")

    words: list[dict] = []
    previous_start = audio_start
    for word in clip_words:
        raw_start = audio_start + float(word["start"])
        raw_end = audio_start + float(word["end"])
        if raw_end <= audio_start or raw_start >= audio_end:
            continue
        word_start = max(audio_start, raw_start)
        word_end = min(audio_end, raw_end)
        if word_end <= word_start:
            word_end = min(audio_end, word_start + 0.08)
        if word_end <= word_start:
            continue
        word_start = max(previous_start, word_start)
        word_end = min(audio_end, max(word_end, word_start + 0.04))
        if word_end <= word_start:
            continue
        words.append({
            **word,
            "start": round(word_start, 3),
            "end": round(word_end, 3),
        })
        previous_start = word_start

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps({"metadata": metadata, "words": words}, ensure_ascii=False, indent=2),
                          encoding="utf-8")
    return words
