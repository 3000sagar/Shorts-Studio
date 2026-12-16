"""Pre-render edit planning and post-render technical checks."""
from __future__ import annotations

import base64
import json
import math
import os
import subprocess
from pathlib import Path
from typing import Any

from .boundary import sentence_context_start, snap_end_to_context
from .captioning import transcribe_clip_words
from .config import load_env
from .utils import probe_duration

CATEGORY_EDITING_GUIDANCE = {
    "gaming": "keep enough gameplay setup to understand the payoff; preserve the action and any real webcam reaction",
    "reaction": "keep the stimulus and the creator's response together when both are present",
    "standup": "preserve the joke setup and punchline together; do not cut the pause that makes the punchline land",
    "podcast": "preserve the question or setup and the complete answer or reveal",
    "talking_head": "preserve the complete thought and its conclusion",
    "tutorial": "preserve the problem, the demonstrated steps, and the visible result",
    "sports": "preserve the build-up, key action, and result",
    "vlog": "preserve enough location and action context to make the moment understandable",
    "animation_other": "preserve the scene's setup and visual payoff",
    "unknown": "preserve the complete thought or visible action and its payoff",
}


def fallback_camera_rect(width: int, height: int) -> str:
    """Use a centered gameplay crop in the lower panel when no facecam exists."""
    if width <= 0 or height <= 0:
        raise ValueError("Source video dimensions must be positive.")
    panel_aspect = 1080 / (1920 - 1152)
    if width / height > panel_aspect:
        crop_width = max(2, int(height * panel_aspect))
        crop_width -= crop_width % 2
        x = (width - crop_width) // 2
        x -= x % 2
        y, crop_height = 0, height - height % 2
    else:
        crop_height = max(2, int(width / panel_aspect))
        crop_height -= crop_height % 2
        y = (height - crop_height) // 2
        y -= y % 2
        x, crop_width = 0, width - width % 2
    return f"{x}:{y}:{crop_width}:{crop_height}"


def _transcript(words: list[dict[str, Any]], start: float, end: float) -> str:
    return " ".join(
        str(word.get("word", "")).strip()
        for word in words
        if float(word.get("start", 0)) < end and float(word.get("end", 0)) > start
        and str(word.get("word", "")).strip()
    )


def _end_options(words: list[dict[str, Any]], minimum: float, maximum: float) -> list[dict[str, Any]]:
    options = []
    for word in words:
        end = round(float(word.get("end", 0)), 3)
        if minimum <= end <= maximum:
            item = {"word": str(word.get("word", "")).strip(), "end": end}
            if item not in options:
                options.append(item)
    return options[-70:]


def validate_recommended_end(
    proposed: Any,
    options: list[dict[str, Any]],
    *,
    minimum: float,
    maximum: float,
    clip_start: float,
    min_duration: float,
    max_duration: float,
) -> float | None:
    """Only accept exact ASR word ends that keep the planned Short in range."""
    if not isinstance(proposed, (int, float)) or isinstance(proposed, bool):
        return None
    end = round(float(proposed), 3)
    allowed = {round(float(option["end"]), 3) for option in options}
    if (end not in allowed or not minimum <= end <= maximum
            or not min_duration <= end - clip_start <= max_duration):
        return None
    return end


def _contact_sheet(video_path: Path, times: list[tuple[str, float]], output: Path) -> bool:
    """Create a compact, time-labeled source storyboard for visual review."""
    try:
        import cv2
        from PIL import Image, ImageDraw
    except ImportError:
        return False
    frames = []
    capture = cv2.VideoCapture(str(video_path))
    try:
        for label, timestamp in times:
            capture.set(cv2.CAP_PROP_POS_MSEC, max(0.0, timestamp) * 1000)
            ok, frame = capture.read()
            if not ok:
                continue
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            tile = Image.fromarray(frame)
            tile.thumbnail((360, 480))
            canvas = Image.new("RGB", (360, 510), "white")
            canvas.paste(tile, ((360 - tile.width) // 2, 30))
            ImageDraw.Draw(canvas).text((9, 7), label, fill="#111111")
            frames.append(canvas)
    finally:
        capture.release()
    if not frames:
        return False
    columns = 3
    rows = math.ceil(len(frames) / columns)
    sheet = Image.new("RGB", (columns * 360, rows * 510), "#e9e7e1")
    for index, frame in enumerate(frames):
        sheet.paste(frame, ((index % columns) * 360, (index // columns) * 510))
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output, format="JPEG", quality=78, optimize=True)
    return True


def _vision_review(
    contact_sheet: Path | None,
    transcript: str,
    end_options: list[dict[str, Any]],
    candidate_start: float,
    candidate_end: float,
    category: str = "gaming",
) -> dict[str, Any]:
    """Use a vision model for editorial notes; never trust its cut times blindly."""
    result: dict[str, Any] = {
        "available": False,
        "main_risk": "",
        "pacing_note": "",
        "hook_note": "",
        "ending_note": "",
        "facecam_bottom": None,
        "recommended_end": None,
        "recommended_end_reason": "",
    }
    env = load_env()
    key = env.get("GROQ_API_KEY")
    if not key or not contact_sheet or not contact_sheet.is_file():
        result["message"] = "Vision review unavailable; transcript and signal-based timing plan used."
        return result

    try:
        from groq import Groq

        encoded = base64.b64encode(contact_sheet.read_bytes()).decode("ascii")
        allowed = json.dumps(end_options, ensure_ascii=False)
        prompt = (
            f"You are planning a {category} YouTube Short BEFORE it is rendered. "
            "The contact sheet shows source frames labeled with source timestamps, in chronological order. "
            f"The selected source interval is {candidate_start:.3f}-{candidate_end:.3f}s. "
            f"Editorial priority: {CATEGORY_EDITING_GUIDANCE.get(category, CATEGORY_EDITING_GUIDANCE['unknown'])}. "
            "Read the transcript and frames together. Select an ending only from the exact word-end options below. "
            "Pick the earliest option that still gives a complete, satisfying payoff and avoids unrelated footage. "
            "Do not cut a spoken sentence just because a section looks slow. If unsure, return null. "
            "Do not propose mid-sentence jump cuts; give pacing advice as a note instead. "
            "Return JSON with keys: main_risk (string), pacing_note (string), hook_note (string), "
            "ending_note (string), facecam_bottom (boolean or null), "
            "recommended_end (number or null, must exactly match an option), "
            "recommended_end_reason (string).\n\n"
            f"Word-end options: {allowed}\n\nTranscript with approximate source times:\n{transcript[:5000]}"
        )
        response = Groq(api_key=key).chat.completions.create(
            model=os.environ.get("GROQ_VISION_MODEL", "qwen/qwen3.8-27b"),
            messages=[{"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {
                    "url": "data:image/jpeg;base64," + encoded,
                }},
            ]}],
            response_format={"type": "json_object"},
            temperature=0.2,
            max_tokens=700,
        )
        parsed = json.loads(response.choices[0].message.content or "{}")
        if not isinstance(parsed, dict):
            raise ValueError("Vision review did not return a JSON object.")
        result.update({
            "available": True,
            "main_risk": str(parsed.get("main_risk", ""))[:400],
            "pacing_note": str(parsed.get("pacing_note", ""))[:500],
            "hook_note": str(parsed.get("hook_note", ""))[:300],
            "ending_note": str(parsed.get("ending_note", ""))[:300],
            "facecam_bottom": parsed.get("facecam_bottom")
            if isinstance(parsed.get("facecam_bottom"), bool) else None,
            "recommended_end_reason": str(parsed.get("recommended_end_reason", ""))[:300],
        })
        proposed = parsed.get("recommended_end")
        if isinstance(proposed, (int, float)) and not isinstance(proposed, bool):
            allowed_ends = {round(float(option["end"]), 3) for option in end_options}
            proposed = round(float(proposed), 3)
            if proposed in allowed_ends:
                result["recommended_end"] = proposed
    except Exception as exc:
        result["message"] = f"Vision review unavailable: {type(exc).__name__}. Transcript timing plan used."
    return result


def prepare_edit_plan(
    video_path: Path,
    candidate: dict[str, Any],
    output_dir: Path,
    cfg: dict[str, Any],
    category: str = "gaming",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Plan hook, story boundaries, and copy before a clip is rendered."""
    original_start = float(candidate["start"])
    original_end = float(candidate["end"])
    original_duration = max(0.1, original_end - original_start)
    cache_path = output_dir / f"_planning_captions_{int(candidate.get('rank', 0)):02d}.json"
    candidate_text = str(candidate.get("transcript_snippet", ""))
    words = transcribe_clip_words(
        video_path, original_start, original_duration, candidate_text, cache_path,
    )

    cutting = cfg.get("cutting", {})
    minimum = float(cutting.get("min_duration", 15.0))
    maximum = float(cutting.get("max_duration", 59.0))
    start_lookback = float(cutting.get("sentence_start_lookback", 5.0))
    end_lookahead = float(cutting.get("sentence_end_lookahead", 8.0))
    source_duration = probe_duration(video_path)
    planned_start = sentence_context_start(original_start, words, max_shift=start_lookback)
    max_end = min(source_duration, planned_start + maximum)
    min_end = max(planned_start + minimum, original_end - 0.35)
    if min_end > max_end:
        planned_start = original_start
        max_end = min(source_duration, planned_start + maximum)
        min_end = min(max_end, max(planned_start + minimum, original_end - 0.35))
    planned_end, ending_reason = snap_end_to_context(
        original_end, words, [], min_end=min_end, max_end=max_end,
        lookahead=end_lookahead,
    )
    planned_start = round(planned_start, 3)
    planned_end = round(planned_end, 3)
    end_options = _end_options(words, min_end, min(max_end, original_end + end_lookahead))

    hook = candidate.get("hook_segment")
    if not isinstance(hook, dict):
        hook = None
    else:
        hook = {"start": round(float(hook.get("start", 0)), 3),
                "end": round(float(hook.get("end", 0)), 3)}
        if not (planned_start <= hook["start"] < hook["end"] <= planned_end):
            hook = None

    # Show the selected hook, setup, selected ending, and the extra context used
    # to spot a later visual payoff or a post-payoff menu transition.
    possible_end = min(source_duration, original_end + end_lookahead)
    sample_points: list[tuple[str, float]] = [
        ("source opening", planned_start + 0.25),
        ("current hook", (hook["start"] + hook["end"]) / 2 if hook else planned_start + 2.0),
        ("selected boundary", max(planned_start + 0.5, original_end - 0.5)),
        ("end context +3s", min(possible_end, original_end + 3.0)),
        ("end context +7s", min(possible_end, original_end + 7.0)),
        ("planned ending", max(planned_start + 0.5, planned_end - 0.35)),
    ]
    unique_points = []
    for label, when in sample_points:
        when = min(source_duration - 0.05, max(0.0, when))
        if all(abs(when - item[1]) > 0.1 for item in unique_points):
            unique_points.append((f"{label} · {when:.2f}s", when))
    contact_sheet = output_dir / f"plan_{int(candidate.get('rank', 0)):02d}.jpg"
    made_sheet = _contact_sheet(video_path, unique_points, contact_sheet)
    transcript_for_review = "\n".join(
        f"{word['start']:.2f}-{word['end']:.2f}s {word.get('word', '')}"
        for word in words
        if original_start - 5 <= float(word.get("start", 0)) <= possible_end
    )
    vision = _vision_review(
        contact_sheet if made_sheet else None, transcript_for_review, end_options,
        original_start, original_end, category=category,
    )

    proposed_end = validate_recommended_end(
        vision.get("recommended_end"), end_options, minimum=min_end,
        maximum=min(max_end, original_end + end_lookahead), clip_start=planned_start,
        min_duration=minimum, max_duration=maximum,
    )
    if proposed_end is not None:
        # The visual suggestion is accepted only at an exact, supplied ASR word end.
        planned_end = proposed_end
        ending_reason = vision.get("recommended_end_reason") or "visual payoff"

    selected_words = [
        word for word in words
        if float(word.get("start", 0)) < planned_end
        and float(word.get("end", 0)) > planned_start
    ]
    final_transcript = _transcript(selected_words, planned_start, planned_end)
    duration = round(planned_end - planned_start, 3)
    plan = {
        "status": "ready",
        "start": planned_start,
        "end": planned_end,
        "duration": duration,
        "ending_reason": str(ending_reason),
        "hook_segment": hook,
        "hook_text": _transcript(selected_words, hook["start"], hook["end"]) if hook else "",
        "opening_note": "Cold open on the selected hook, then return to the setup." if hook else "Keep the original opening; no safe hook window was found.",
        "setup_note": final_transcript[:260],
        "ending_note": " ".join(word.get("word", "") for word in selected_words[-14:]),
        "transcript": final_transcript,
        "transcript_word_count": len(selected_words),
        "vision_review": vision,
        "contact_sheet": contact_sheet.name if made_sheet else None,
        "plan_version": 1,
        "content_category": category,
        "rendered": False,
    }
    plan["end_options"] = end_options
    plan["words_file"] = f"_planned_words_{int(candidate.get('rank', 0)):02d}.json"
    (output_dir / plan["words_file"]).write_text(
        json.dumps(selected_words, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    plan["contact_sheet_url"] = f"/files/{output_dir.parent.name}/clips/{contact_sheet.name}" if made_sheet else None
    return plan, selected_words


def validate_rendered_clip(
    path: Path, expected_duration: float, *, require_audio: bool = True,
) -> dict[str, Any]:
    """Fail the render gate on missing streams, wrong orientation, or bad duration."""
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=codec_type,width,height:format=duration", "-of", "json", str(path)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20,
    )
    if result.returncode != 0:
        return {"passed": False, "issues": ["FFprobe could not read the rendered MP4."]}
    try:
        data = json.loads(result.stdout)
        streams = data.get("streams", [])
        duration = float(data.get("format", {}).get("duration", 0))
    except (json.JSONDecodeError, TypeError, ValueError):
        return {"passed": False, "issues": ["Rendered MP4 metadata is invalid."]}
    video = next((stream for stream in streams if stream.get("codec_type") == "video"), None)
    audio = next((stream for stream in streams if stream.get("codec_type") == "audio"), None)
    issues = []
    if video is None:
        issues.append("Rendered MP4 has no video stream.")
    elif int(video.get("width", 0)) < int(video.get("height", 0)):
        if (int(video.get("width", 0)), int(video.get("height", 0))) != (1080, 1920):
            issues.append("Rendered video is vertical but not 1080x1920.")
    else:
        issues.append("Rendered video is not vertical.")
    if require_audio and audio is None:
        issues.append("Rendered MP4 has no audio stream.")
    if duration <= 0 or abs(duration - expected_duration) > 1.0:
        issues.append("Rendered duration does not match the approved edit plan.")
    return {
        "passed": not issues,
        "duration": round(duration, 3),
        "resolution": ([int(video.get("width", 0)), int(video.get("height", 0))] if video else None),
        "has_audio": audio is not None,
        "issues": issues,
    }
