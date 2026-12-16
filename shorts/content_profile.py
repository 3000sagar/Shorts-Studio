"""Content classification and conservative layout selection for Shorts."""
from __future__ import annotations

import base64
import json
import logging
from pathlib import Path
from typing import Any

from .config import load_env

logger = logging.getLogger("shorts")

CATEGORIES = (
    "gaming", "reaction", "standup", "podcast", "talking_head",
    "tutorial", "sports", "vlog", "animation_other", "unknown",
)
LAYOUTS = ("gameplay_split", "portrait_focus", "full_frame")
DEFAULT_LAYOUT = {
    "gaming": "gameplay_split",
    "reaction": "full_frame",
    "standup": "portrait_focus",
    "podcast": "full_frame",
    "talking_head": "portrait_focus",
    "tutorial": "full_frame",
    "sports": "full_frame",
    "vlog": "portrait_focus",
    "animation_other": "full_frame",
    "unknown": "full_frame",
}


def normalize_profile(value: Any) -> dict[str, Any]:
    """Validate a model response and fail safely to an explicit manual choice."""
    if not isinstance(value, dict):
        value = {}
    category = value.get("category")
    if category not in CATEGORIES:
        category = "unknown"
    layout = value.get("layout")
    if layout not in LAYOUTS:
        layout = DEFAULT_LAYOUT[category]
    if category != "gaming" and layout == "gameplay_split":
        layout = DEFAULT_LAYOUT[category]
    try:
        confidence = float(value.get("confidence", 0))
    except (TypeError, ValueError):
        confidence = 0.0
    if not 0 <= confidence <= 1:
        confidence = 0.0
    reason = str(value.get("reason", ""))[:400]
    evidence = value.get("evidence", [])
    if not isinstance(evidence, list):
        evidence = []
    return {
        "category": category,
        "layout": layout,
        "confidence": round(confidence, 3),
        "reason": reason,
        "evidence": [str(item)[:180] for item in evidence[:5]],
        "needs_manual_choice": category == "unknown" or confidence < 0.55,
        "profile_version": 1,
    }


def resolve_layout(category: str, suggested_layout: str | None, has_facecam: bool | None = None) -> str:
    """Resolve the confirmed category to a safe layout for a selected clip."""
    if category not in CATEGORIES:
        category = "unknown"
    if category == "gaming":
        if has_facecam is False:
            return "full_frame"
        return "gameplay_split"
    if suggested_layout in LAYOUTS and suggested_layout != "gameplay_split":
        return suggested_layout
    return DEFAULT_LAYOUT[category]


def make_contact_sheet(video_path: Path, output: Path, samples: int = 9) -> bool:
    """Sample frames evenly across a video for a compact visual classifier input."""
    try:
        import cv2
        from PIL import Image, ImageDraw
    except ImportError:
        return False
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return False
    duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / max(0.1, cap.get(cv2.CAP_PROP_FPS))
    if duration <= 0:
        cap.release()
        return False
    tiles = []
    try:
        for i in range(samples):
            timestamp = duration * (i + 0.5) / samples
            cap.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            image.thumbnail((320, 220))
            tile = Image.new("RGB", (336, 250), "white")
            tile.paste(image, ((336 - image.width) // 2, 24 + (220 - image.height) // 2))
            ImageDraw.Draw(tile).text((8, 5), f"{timestamp:.1f}s", fill="#111111")
            tiles.append(tile)
    finally:
        cap.release()
    if not tiles:
        return False
    columns = 3
    rows = (len(tiles) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * 336, rows * 250), "#dedbd4")
    for index, tile in enumerate(tiles):
        sheet.paste(tile, ((index % columns) * 336, (index // columns) * 250))
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output, "JPEG", quality=78, optimize=True)
    return True


def classify_content(video_path: Path, title: str, output_dir: Path) -> tuple[dict[str, Any], str | None]:
    """Classify sampled frames using optional Groq vision; otherwise request manual choice."""
    sheet_path = output_dir / "category_contact_sheet.jpg"
    made_sheet = make_contact_sheet(video_path, sheet_path)
    profile: dict[str, Any] = {
        "category": "unknown", "layout": "full_frame", "confidence": 0.0,
        "reason": "Automatic visual classification is unavailable; choose the closest format.",
        "evidence": [], "needs_manual_choice": True, "profile_version": 1,
        "contact_sheet": sheet_path.name if made_sheet else None,
    }
    if not made_sheet:
        profile["reason"] = "Could not sample source frames; choose the category and layout manually."
        return profile, None
    env = load_env()
    key = env.get("GROQ_API_KEY")
    if not key:
        profile["reason"] = "GROQ_API_KEY is not configured; choose the category and layout manually."
        return profile, sheet_path.name
    try:
        from groq import Groq
        encoded = base64.b64encode(sheet_path.read_bytes()).decode("ascii")
        categories = ", ".join(CATEGORIES)
        layouts = ", ".join(LAYOUTS)
        prompt = (
            "Classify the dominant video format from these timestamped frames. "
            "Distinguish content category from composition: a reaction video may already show both people and source; "
            "gaming may or may not have a webcam; do not infer a webcam from a face inside the game. "
            "Pick one category and one suggested layout. Use unknown and low confidence if uncertain. "
            "Categories: " + categories + ". Layouts: " + layouts + ". "
            "Return JSON only with category, layout, confidence from 0 to 1, reason, and evidence (short strings).\n"
            f"Video title (weak clue only): {title[:180]}"
        )
        response = Groq(api_key=key).chat.completions.create(
            model=env.get("GROQ_VISION_MODEL") or "qwen/qwen3.8-27b",
            messages=[{"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + encoded}},
            ]}],
            response_format={"type": "json_object"}, temperature=0.1, max_tokens=500,
        )
        raw = json.loads(response.choices[0].message.content or "{}")
        profile.update(normalize_profile(raw))
        profile["contact_sheet"] = sheet_path.name
    except Exception as exc:
        logger.warning("Content classification unavailable: %s", exc)
        profile["reason"] = f"Visual classification failed ({type(exc).__name__}); choose manually."
    return profile, sheet_path.name
