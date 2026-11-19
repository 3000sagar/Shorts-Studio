"""
Clip rendering via gameclip.py subprocess.

Calls gameclip.py with --start, --dur, --words, --cam for each candidate.
If gameclip.py is not found, logs a clear error and skips rendering.
"""
from __future__ import annotations

import json
import logging
import shutil
import subprocess
import sys
from pathlib import Path

logger = logging.getLogger("shorts")

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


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
    cam_rect: str = "1450:780:470:300",
    game_rect: str | None = None,
    python_exe: str | None = None,
) -> bool:
    """
    Render a single clip using gameclip.py subprocess.
    
    Calls: gameclip.py -i <video> -o <out> --cam <cam> --start <s> --dur <d> --words <file>
    """
    start = float(candidate["start"])
    dur = float(candidate["length"])

    # Prepare words JSON file for gameclip.py
    temp_words_file: Path | None = None
    if words_path and words_path.exists():
        actual_words_file = words_path
    else:
        # Create a temporary words file containing words for this clip
        temp_words_file = output_path.parent / f"_words_{candidate.get('rank', 0):02d}.json"
        snippet = candidate.get("transcript_snippet", "").strip()
        if not snippet or snippet == "(no speech)":
            words_data = [{"word": "CLIP", "start": start + 0.1, "end": start + 0.5}]
        else:
            # Generate word timings spread across the clip if word timestamps not provided directly
            words_tokens = [t for t in snippet.split() if t]
            step = dur / max(1, len(words_tokens))
            words_data = [
                {"word": t, "start": round(start + i * step, 2), "end": round(start + (i + 0.8) * step, 2)}
                for i, t in enumerate(words_tokens)
            ]
        temp_words_file.write_text(json.dumps(words_data), encoding="utf-8")
        actual_words_file = temp_words_file

    cmd = [
        python_exe or sys.executable,
        str(gameclip_path),
        "-i", str(video_path),
        "-o", str(output_path),
        "--cam", cam_rect,
        "--start", str(start),
        "--dur", str(dur),
        "--words", str(actual_words_file),
    ]

    if game_rect:
        cmd.extend(["--game", game_rect])

    logger.info(f"Rendering clip via gameclip.py: {output_path.name} (start={start:.1f}s, dur={dur:.1f}s)")

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=300,
            cwd=str(_PROJECT_ROOT),
        )
        if result.returncode != 0:
            logger.error(f"gameclip.py failed for {output_path.name}: {result.stderr[:300]}")
            return False
        return True
    except subprocess.TimeoutExpired:
        logger.error(f"gameclip.py timed out for {output_path.name}")
        return False
    except FileNotFoundError:
        logger.error(f"gameclip.py not found at {gameclip_path}")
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
    cam_rect: str = "1450:780:470:300",
    game_rect: str | None = None,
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

    logger.info(f"Rendered {len(rendered)}/{min(top_n, len(candidates))} clips")
    return rendered
