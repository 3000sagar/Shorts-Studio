"""
Clip rendering via gameclip.py subprocess.

Calls gameclip.py with --start, --dur, --words, --cam for each candidate.
If gameclip.py is not found, logs a clear error and skips rendering.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable

from .control import wait_if_paused
from .captioning import transcribe_clip_words
from .boundary import sentence_context_start, snap_end_to_context
from .config import load_config
from .romanize import romanize_hindi
from .hooks import HOOK_VERSION
from .utils import fmt_time, probe_duration

logger = logging.getLogger("shorts")

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
RENDER_LAYOUT_VERSION = 2


def auto_cam_rect(video_path: Path, start: float = 0.0, end: float | None = None) -> str:
    """Find a stable facecam anywhere in a source video and return its crop.

    A face that appears in roughly the same place across sampled frames is
    treated as the facecam; transient in-game faces are unlikely to form the
    same stable cluster. The source facecam stays embedded in the gameplay
    panel, while this crop is enlarged into the lower panel.
    """
    import cv2

    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height:format=duration", "-of", "json", str(video_path)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20,
    )
    if probe.returncode != 0:
        raise ValueError("Could not read source dimensions to detect the facecam crop.")
    details = json.loads(probe.stdout)
    streams = details.get("streams", [])
    if not streams:
        raise ValueError("The source video has no readable video stream for facecam detection.")
    width, height = int(streams[0]["width"]), int(streams[0]["height"])
    duration = float(details.get("format", {}).get("duration", 0) or 0)
    if duration <= 0:
        raise ValueError("Could not read source duration for facecam detection.")

    logger.info("Loading the small YuNet face detector for automatic webcam cropping")
    try:
        from huggingface_hub import hf_hub_download
        model_path = hf_hub_download(
            repo_id="opencv/face_detection_yunet",
            filename="face_detection_yunet_2023mar.onnx",
        )
    except Exception as exc:
        raise RuntimeError(
            "Could not load the small face detector for automatic webcam cropping. "
            "Check the internet connection for its first download, or enter the "
            "facecam source-pixel crop as x:y:width:height."
        ) from exc
    detector = cv2.FaceDetectorYN.create(
        model_path, "", (320, 320), score_threshold=0.85,
        nms_threshold=0.3, top_k=5000,
    )

    interval_start = max(0.0, min(duration, float(start)))
    interval_end = duration if end is None else max(interval_start, min(duration, float(end)))
    if interval_end - interval_start < 0.5:
        interval_start, interval_end = 0.0, duration
    sample_count = 16
    capture = cv2.VideoCapture(str(video_path))
    detections: list[tuple[int, float, float, float, float, float]] = []
    try:
        for frame_index in range(sample_count):
            timestamp = interval_start + (interval_end - interval_start) * (frame_index + 0.5) / sample_count
            capture.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
            ok, frame = capture.read()
            if not ok or frame is None:
                continue

            frame_h, frame_w = frame.shape[:2]
            scale = min(320 / frame_w, 320 / frame_h)
            resized_w = max(1, round(frame_w * scale))
            resized_h = max(1, round(frame_h * scale))
            resized = cv2.resize(frame, (resized_w, resized_h), interpolation=cv2.INTER_AREA)
            canvas = cv2.copyMakeBorder(
                resized,
                top=(320 - resized_h) // 2,
                bottom=320 - resized_h - (320 - resized_h) // 2,
                left=(320 - resized_w) // 2,
                right=320 - resized_w - (320 - resized_w) // 2,
                borderType=cv2.BORDER_CONSTANT, value=(0, 0, 0),
            )
            _, faces = detector.detect(canvas)
            if faces is None:
                continue
            offset_x, offset_y = (320 - resized_w) / 2, (320 - resized_h) / 2
            for face in faces:
                fx, fy, fw, fh = (float(value) for value in face[:4])
                score = float(face[-1])
                detections.append((
                    frame_index,
                    max(0.0, min(float(width), (fx + fw / 2 - offset_x) / scale)),
                    max(0.0, min(float(height), (fy + fh / 2 - offset_y) / scale)),
                    fw / scale, fh / scale, score,
                ))
    finally:
        capture.release()

    if not detections:
        raise ValueError(
            "Auto facecam detection could not find a face in the sampled frames. "
            "Enter the facecam source-pixel crop as x:y:width:height and retry."
        )

    # Select the face location repeated across the most different timestamps.
    # This favors the streamer inset over faces that move through gameplay.
    radius = max(48.0, height * 0.08)
    best: list[tuple[int, float, float, float, float, float]] = []
    best_key: tuple[int, float] = (-1, -1.0)
    for seed in detections:
        per_frame: dict[int, tuple[int, float, float, float, float, float]] = {}
        for detection in detections:
            dx, dy = detection[1] - seed[1], detection[2] - seed[2]
            if dx * dx + dy * dy > radius * radius:
                continue
            existing = per_frame.get(detection[0])
            if existing is None or detection[5] > existing[5]:
                per_frame[detection[0]] = detection
        cluster = list(per_frame.values())
        key = (len(cluster), sum(face[5] for face in cluster))
        if key > best_key:
            best, best_key = cluster, key

    if len(best) < max(2, sample_count // 5):
        raise ValueError(
            "Auto facecam detection did not find a stable face across the video. "
            "Enter the facecam source-pixel crop as x:y:width:height and retry."
        )

    import statistics
    center_x = statistics.median(face[1] for face in best)
    center_y = statistics.median(face[2] for face in best)
    face_width = statistics.median(face[3] for face in best)
    # The face box sits inside the webcam inset; include shoulders and a little
    # background without including a large amount of gameplay around it.
    panel_aspect = 1080 / (1920 - 1152)
    crop_width = int(max(width * 0.16, min(width * 0.35, face_width * 3.0)))
    crop_height = int(crop_width / panel_aspect)
    crop_width -= crop_width % 2
    crop_height -= crop_height % 2
    x = max(0, min(width - crop_width, round(center_x - crop_width / 2)))
    y = max(0, min(height - crop_height, round(center_y - crop_height / 2)))
    x -= x % 2
    y -= y % 2
    logger.info("Detected stable facecam near source center %.1f%%, %.1f%%; crop=%d:%d:%d:%d",
                center_x / width * 100, center_y / height * 100,
                x, y, crop_width, crop_height)
    return f"{x}:{y}:{crop_width}:{crop_height}"


def find_gameclip() -> Path | None:
    """Find gameclip.py in the project directory."""
    candidates = [
        _PROJECT_ROOT / "gameclip.py",
        _PROJECT_ROOT / "gameclip" / "gameclip.py",
        _PROJECT_ROOT / "scripts" / "gameclip.py",
    ]
    for p in candidates:
        if p.exists():
            return p

    # Also check PATH
    if shutil.which("gameclip") is not None:
        return Path(shutil.which("gameclip"))

    return None


def render_clip(
    gameclip_path: Path,
    video_path: Path,
    candidate: dict,
    output_path: Path,
    words_path: Path | None = None,
    cam_rect: str | None = "auto",
    game_rect: str | None = None,
    layout: str = "gameplay_split",
    focus_x: float = 0.5,
    python_exe: str | None = None,
    progress: Callable[[str], None] | None = None,
) -> bool:
    """
    Render a single clip using gameclip.py subprocess.
    
    Calls: gameclip.py -i <video> -o <out> --cam <cam> --start <s> --dur <d> --words <file>
    """
    start = float(candidate["start"])
    dur = float(candidate["length"])
    if layout == "gameplay_split" and cam_rect and cam_rect.strip().lower() == "auto":
        cam_rect = auto_cam_rect(video_path, start, start + dur)

    # Re-transcribe this exact short so old full-video ASR errors do not leak
    # into captions. Keep a cache so a retry does not repeat speech recognition.
    temp_words_file = output_path.parent / f"_words_{candidate.get('rank', 0):02d}.json"
    caption_cache = output_path.parent / f"_captions_{candidate.get('rank', 0):02d}.json"
    candidate_text = str(candidate.get("transcript_snippet", ""))
    if words_path and words_path.exists():
        loaded_words = json.loads(words_path.read_text(encoding="utf-8"))
        if isinstance(loaded_words, dict) and "words" in loaded_words:
            words_data = loaded_words["words"]
        elif isinstance(loaded_words, dict) and "segments" in loaded_words:
            words_data = [word for segment in loaded_words["segments"]
                          for word in segment.get("words", [])]
        else:
            words_data = loaded_words
    else:
        if progress:
            model_name = os.environ.get("CAPTION_WHISPER_MODEL", "large-v3")
            progress(f"Transcribing with {model_name}; the first model load can take a few minutes")
        words_data = transcribe_clip_words(
            video_path, start, dur, candidate_text, caption_cache,
        )
        old_start, old_end = start, start + dur
        cutting = load_config().get("cutting", {})
        max_duration = float(cutting.get("max_duration", 59))
        min_duration = float(cutting.get("min_duration", 15))
        end_lookahead = float(cutting.get("sentence_end_lookahead", 8.0))
        start_lookback = float(cutting.get("sentence_start_lookback", 5.0))
        source_duration = probe_duration(video_path)
        start = sentence_context_start(old_start, words_data, max_shift=start_lookback)
        max_end = min(source_duration, start + max_duration)
        min_end = max(start + min_duration, old_end - 0.35)
        if min_end > max_end:
            start = old_start
            max_end = min(source_duration, start + max_duration)
            min_end = min(max_end, max(start + min_duration, old_end - 0.35))
        end, ending_reason = snap_end_to_context(
            old_end, words_data, [], min_end=min_end, max_end=max_end,
            lookahead=end_lookahead,
        )
        if end - start < min_duration:
            end = min(source_duration, start + min_duration)
        if end - start > max_duration:
            end = start + max_duration

        start = round(start, 2)
        end = round(end, 2)
        dur = round(max(0.1, end - start), 2)
        words_data = [word for word in words_data
                      if float(word.get("start", 0)) < end and float(word.get("end", 0)) > start]
        candidate.update({
            "start": start,
            "end": end,
            "length": dur,
            "timestamp": f"{fmt_time(start)} - {fmt_time(end)}",
            "ending_reason": ending_reason,
            "words": words_data,
            "transcript_snippet": " ".join(str(word.get("word", "")) for word in words_data[:60])
                                  or "(no speech)",
        })
        if progress:
            progress(f"Cut ends at {ending_reason}; encoding the vertical video")
    roman_words = []
    for word in words_data:
        item = dict(word)
        text_key = "word" if "word" in item else "text" if "text" in item else None
        if text_key and isinstance(item[text_key], str):
            item[text_key] = romanize_hindi(item[text_key])
        roman_words.append(item)
    temp_words_file.write_text(json.dumps(roman_words, ensure_ascii=False), encoding="utf-8")
    actual_words_file = temp_words_file

    cmd = [
        python_exe or sys.executable,
        str(gameclip_path),
        "-i", str(video_path),
        "-o", str(output_path),
        "--start", str(start),
        "--dur", str(dur),
        "--words", str(actual_words_file),
        "--layout", layout,
        "--focus-x", str(max(0.0, min(1.0, float(focus_x)))),
    ]
    if cam_rect:
        cmd.extend(["--cam", cam_rect])

    hook_segment = candidate.get("hook_segment")
    if isinstance(hook_segment, dict):
        hook_start = float(hook_segment.get("start", start)) - start
        hook_end = float(hook_segment.get("end", start)) - start
        if hook_start > 0.01 and hook_end > hook_start and hook_end < dur - 0.01:
            cmd.extend(["--hook-start", f"{hook_start:.3f}", "--hook-end", f"{hook_end:.3f}"])
            candidate["render_hook_segment"] = {
                **hook_segment,
                "offset_start": round(hook_start, 3),
                "offset_end": round(hook_end, 3),
                "moved_to_opening": True,
            }
        else:
            candidate["render_hook_segment"] = {
                **hook_segment,
                "moved_to_opening": False,
            }
    candidate["render_hook_version"] = HOOK_VERSION

    if game_rect:
        cmd.extend(["--game", game_rect])

    if progress:
        progress("Encoding the vertical video with synced captions")
    logger.info(f"Rendering clip via gameclip.py: {output_path.name} (start={start:.1f}s, dur={dur:.1f}s)")

    try:
        child_env = os.environ.copy()
        # gameclip prints caption text while preparing ASS subtitles. On Windows,
        # the default console encoding may not support Devanagari or emoji and
        # can terminate the render before FFmpeg starts.
        child_env["PYTHONIOENCODING"] = "utf-8:replace"
        child_env["PYTHONUTF8"] = "1"
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=300,
            cwd=str(_PROJECT_ROOT),
            env=child_env,
        )
        if result.returncode != 0:
            detail = result.stderr.strip()[-1200:] or f"gameclip.py exited with code {result.returncode}"
            candidate["render_error"] = detail
            logger.error(f"gameclip.py failed for {output_path.name}: {detail}")
            return False
        candidate.pop("render_error", None)
        return True
    except subprocess.TimeoutExpired as exc:
        detail = f"Render timed out after {exc.timeout} seconds."
        candidate["render_error"] = detail
        logger.error(f"gameclip.py timed out for {output_path.name}")
        return False
    except FileNotFoundError:
        detail = f"Python or gameclip.py was not found: {gameclip_path}"
        candidate["render_error"] = detail
        logger.error(detail)
        return False
    finally:
        if temp_words_file and temp_words_file.exists():
            try:
                temp_words_file.unlink()
            except OSError:
                pass


def render_candidates(
    candidates: list[dict],
    video_path: Path,
    output_dir: Path,
    top_n: int = 10,
    words_path: Path | None = None,
    cam_rect: str = "auto",
    game_rect: str | None = None,
    pause_file: Path | None = None,
) -> list[Path]:
    """
    Render top N candidates using gameclip.py.
    Returns list of successfully rendered clip paths.
    """
    gameclip = find_gameclip()
    if gameclip is None:
        logger.error(
            "gameclip.py NOT FOUND in the project.\n"
            "  Cannot render clips without it.\n"
            "  Looked in: project root, gameclip/, scripts/\n"
            "  Please add gameclip.py to the project directory."
        )
        return []

    logger.info(f"Found gameclip.py at: {gameclip}")
    output_dir.mkdir(parents=True, exist_ok=True)

    rendered: list[Path] = []
    for c in candidates[:top_n]:
        rank = c.get("rank", len(rendered) + 1)
        wait_if_paused(pause_file, f"before rendering candidate #{rank}")
        out_path = output_dir / f"clip_{rank:02d}.mp4"
        if render_clip(
            gameclip_path=gameclip,
            video_path=video_path,
            candidate=c,
            output_path=out_path,
            words_path=words_path,
            cam_rect=cam_rect,
            game_rect=game_rect,
        ):
            rendered.append(out_path)
        wait_if_paused(pause_file, f"after rendering candidate #{rank}")

    logger.info(f"Rendered {len(rendered)}/{min(top_n, len(candidates))} clips")
    return rendered
