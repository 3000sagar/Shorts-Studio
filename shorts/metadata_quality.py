"""Small, deterministic checks for clip-specific upload titles."""
from __future__ import annotations

import re


_GENERIC_TITLES = {
    "gameplay short", "gaming short", "gameplay clip", "gaming clip",
    "gameplay highlights", "gaming highlights", "gta gameplay", "gta 5 gameplay",
    "gta 6 gameplay", "a gameplay moment", "the gameplay moment", "gameplay moment",
    "the clutch moment", "epic gaming moment", "crazy gaming moment",
    "best gaming moment", "short video", "youtube short", "new short",
}


def title_is_generic(title: str) -> bool:
    """Return whether a title is blank or one of the common non-specific labels."""
    normalized = re.sub(r"[^a-z0-9]+", " ", str(title).casefold()).strip()
    normalized = re.sub(r"\s+", " ", normalized)
    return not normalized or normalized in _GENERIC_TITLES


def title_from_transcript(transcript: str) -> str:
    """Use a complete, specific transcript phrase; never invent context."""
    text = re.sub(r"\s+", " ", str(transcript).replace("(no speech)", "")).strip()
    if not text:
        return ""

    sentences = re.split(r"(?<=[.!?])\s+", text)
    for sentence in sentences:
        phrase = sentence.strip().rstrip(".!?\"'“” ")
        if 12 <= len(phrase) <= 60 and not title_is_generic(phrase):
            return phrase

    phrase = text[:60].rsplit(" ", 1)[0].rstrip(".!?\"'“” ")
    if len(phrase) >= 12 and len(re.findall(r"\w+", phrase)) >= 3 and not title_is_generic(phrase):
        return phrase
    return ""
