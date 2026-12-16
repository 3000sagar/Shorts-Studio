"""Create editable, transcript-grounded YouTube Shorts packaging suggestions."""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from .utils import probe_duration
from .metadata_quality import title_from_transcript


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip(" \t\r\n\"'“”")


def _title_from_transcript(text: str, source_title: str = "") -> str:
    # Never reuse the full source title as if it described this selected moment.
    return title_from_transcript(text)


def _thumbnail_phrase(title: str, transcript: str, category: str = "gaming") -> str:
    """Make a compact overlay phrase from source words, not a second title."""
    stop = {"the", "a", "an", "and", "or", "but", "to", "of", "in", "on", "with",
            "is", "it", "this", "that", "i", "you", "we", "they", "he", "she", "my",
            "your", "was", "are", "for", "so", "then", "just"}
    title_words = {word.casefold() for word in re.findall(r"[\w']+", title)}
    source_words = re.findall(r"[\w']+", transcript)
    distinct = [word for word in source_words
                if word.casefold() not in stop and word.casefold() not in title_words]
    if len(distinct) < 2:
        distinct = [word for word in source_words if word.casefold() not in stop]
    if not distinct:
        distinct = [word for word in re.findall(r"[\w']+", title) if word.casefold() not in stop]
    return " ".join(distinct[:3]).upper()


def build_packaging(candidate: dict, source_title: str, category: str | None = None) -> dict:
    transcript = str(candidate.get("transcript_snippet", ""))
    category = category or candidate.get("content_category", "gaming")
    title = _title_from_transcript(transcript)
    thumbnail_text = _thumbnail_phrase(title, transcript, category) if title else ""
    category_terms = {
        "gaming": ["gaming", "gameplay", "gaming shorts"],
        "reaction": ["reaction", "commentary", "reaction shorts"],
        "standup": ["stand-up comedy", "comedy", "comedy shorts"],
        "podcast": ["podcast", "interview", "podcast clips"],
        "talking_head": ["storytime", "commentary", "shorts"],
        "tutorial": ["tutorial", "how to", "shorts"],
        "sports": ["sports", "highlights", "sports shorts"],
        "vlog": ["vlog", "travel", "shorts"],
        "animation_other": ["animation", "short film", "shorts"],
        "unknown": ["shorts"],
    }
    tags = category_terms.get(category, ["shorts"]) + ["shorts"]
    for word in re.findall(r"[\w']{4,}", title.lower()):
        if word not in tags and word not in {"this", "that", "with", "from", "have", "your", "just"}:
            tags.append(word)
        if len(tags) >= 10:
            break
    hashtag = {"gaming": "#Gaming", "standup": "#Comedy", "podcast": "#Podcast",
               "sports": "#Sports", "tutorial": "#HowTo", "reaction": "#Reaction"}.get(category, "")
    caption = " ".join(part for part in (title, "#Shorts", hashtag) if part) if title else ""
    desc = "\n\n".join(part for part in (title, " ".join(part for part in ("#Shorts", hashtag) if part)) if part) if title else ""
    package = {"title": title, "thumbnail_text": thumbnail_text, "caption": caption,
               "description": desc, "tags": tags, "thumbnail_index": 1,
               "privacy_status": "public"}
    if not title:
        package["tags"] = []
        package["generation_note"] = (
            "No usable speech was detected. Add a specific title and review the source moment before upload."
        )
    return package


def _font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (["C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/segoeuib.ttf"] if bold
                  else ["C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/segoeui.ttf"])
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            pass
    return ImageFont.load_default()


def _wrap(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont,
          max_width: int) -> list[str]:
    words, lines, line = text.split(), [], ""
    for word in words:
        trial = f"{line} {word}".strip()
        if line and draw.textbbox((0, 0), trial, font=font)[2] > max_width:
            lines.append(line)
            line = word
        else:
            line = trial
    if line:
        lines.append(line)
    return lines[:3]


def create_thumbnails(clip_path: Path, output_dir: Path, title: str,
                      thumbnail_text: str | None = None) -> list[str]:
    """Extract three frames and render vertical, readable thumbnail JPGs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    made: list[str] = []
    # Frames at 22%, 50%, and 78% give the user distinct action choices.
    duration = probe_duration(clip_path)
    for index, fraction in enumerate((0.22, 0.50, 0.78)):
        frame = output_dir / f"thumb_frame_{index}.jpg"
        result = subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-ss", str(max(0.1, duration * fraction)),
             "-i", str(clip_path), "-frames:v", "1", "-vf", "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920", str(frame)],
            capture_output=True, timeout=30,
        )
        if result.returncode != 0 or not frame.exists():
            continue
        try:
            with Image.open(frame) as opened:
                image = opened.convert("RGB")
            draw = ImageDraw.Draw(image, "RGBA")
            # Top gradient-like panels preserve contrast without covering the play.
            draw.rounded_rectangle((52, 82, 1028, 615), radius=42, fill=(9, 12, 19, 205))
            font = _font(94)
            overlay = _clean(thumbnail_text or _thumbnail_phrase(title, title)).upper()
            lines = _wrap(draw, overlay, font, 860)
            y = 145
            for line in lines:
                draw.text((96, y + 7), line, font=font, fill=(0, 0, 0, 240), stroke_width=8,
                          stroke_fill=(0, 0, 0, 240))
                draw.text((96, y), line, font=font, fill=(255, 255, 255, 255),
                          stroke_width=1, stroke_fill=(255, 255, 255, 255))
                y += 120
            draw.rounded_rectangle((68, 1775, 445, 1865), radius=28, fill=(85, 203, 152, 245))
            draw.text((105, 1787), "GAMEPLAY", font=_font(46), fill=(12, 32, 24, 255))
            target = output_dir / f"thumbnail_{index + 1}.jpg"
            image.save(target, quality=91, optimize=True)
            made.append(str(target))
        except (OSError, ValueError):
            continue
        finally:
            frame.unlink(missing_ok=True)
    return made
