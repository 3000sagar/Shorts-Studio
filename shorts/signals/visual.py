"""
Signal 5: Visual — motion energy and scene-change bursts.

Uses ffmpeg's scene detection filter. This is the main signal when the
streamer is silent.
"""
from __future__ import annotations

import logging
import re
import subprocess
from pathlib import Path

import numpy as np

from ..utils import STEP, percentile_norm, smooth, cache_dir, file_hash, save_cache_npy, load_cached_npy

logger = logging.getLogger("shorts")


# HUD minimap detection (Spider-Man 2 specific, off by default)
HUD_BOX = (0.83, 0.98, 0.80, 0.96)
HUD_BLUE_FRAC = 0.12  # fraction of "map blue" pixels in HUD_BOX that counts as HUD present
HUD_FLOOR = 0.2       # score multiplier when no HUD (1.0 when HUD is fully present)


def _extract_scene_scores(video_path: Path, threshold: float = 27.0) -> list[tuple[float, float]]:
    """
    Use ffmpeg's scdet (scene detection) filter to find scene changes.
    Returns list of (timestamp, score) tuples.
    """
    cmd = [
        "ffmpeg", "-v", "quiet", "-i", str(video_path),
        "-vf", f"select='gt(scene,0.2)',showinfo",
        "-an", "-f", "null", "-"
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    # Parse showinfo output from stderr
    scenes: list[tuple[float, float]] = []
    # showinfo lines look like: [Parsed_showinfo_1 ...] n:... pts_time:12.345 ...
    pts_re = re.compile(r"pts_time:\s*([\d.]+)")
    for line in result.stderr.split("\n"):
        if "pts_time:" in line:
            m = pts_re.search(line)
            if m:
                ts = float(m.group(1))
                scenes.append((ts, 1.0))
    return scenes


def _extract_motion_and_hud(
    video_path: Path,
    check_hud: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    """
    Extract frame-to-frame motion energy and optional Spider-Man 2 HUD presence.
    Reused from moments.py.
    """
    w, h = 160, 90
    fsz = w * h * 3
    fps = 1.0 / STEP  # 2 fps
    x0, x1 = int(HUD_BOX[0] * w), int(HUD_BOX[1] * w)
    y0, y1 = int(HUD_BOX[2] * h), int(HUD_BOX[3] * h)

    cmd = [
        "ffmpeg", "-v", "error", "-i", str(video_path), "-an",
        "-vf", f"fps={fps},scale={w}:{h}", "-pix_fmt", "rgb24",
        "-f", "rawvideo", "-"
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    motion_vals: list[float] = []
    hud_factors: list[float] = []
    prev_gray = None

    while True:
        data = proc.stdout.read(fsz)
        if len(data) < fsz:
            break
        frame = np.frombuffer(data, dtype=np.uint8).reshape(h, w, 3)
        gray = frame.astype(np.float32).mean(axis=2).ravel()

        if prev_gray is not None:
            diff = float(np.abs(gray - prev_gray).mean())
            motion_vals.append(diff)
        else:
            motion_vals.append(0.0)

        if check_hud:
            box = frame[y0:y1, x0:x1].astype(np.int16)
            r, g, b = box[..., 0], box[..., 1], box[..., 2]
            mask = (b > 110) & (b > r + 50) & (b > g + 10)
            blue_frac = float(mask.mean())
            factor = 1.0 if blue_frac >= HUD_BLUE_FRAC else HUD_FLOOR
            hud_factors.append(factor)

        prev_gray = gray

    proc.stdout.close()
    proc.wait()
    motion = np.array(motion_vals, dtype=np.float32)
    hud = np.array(hud_factors, dtype=np.float32) if check_hud else None
    return motion, hud


def extract_visual_signal(
    video_path: Path,
    cfg: dict,
    project_root: Path,
) -> np.ndarray | None:
    """
    Combined visual signal: motion energy + scene-change burst density,
    with optional HUD cutscene demotion (off by default).
    """
    visual_cfg = cfg.get("signals", {}).get("visual", {})
    threshold = float(visual_cfg.get("scene_threshold", 27.0))
    check_hud = bool(visual_cfg.get("hud_check", False))

    # Check cache
    cdir = cache_dir(project_root)
    fh = file_hash(video_path)
    suffix = "_visual_hud.npy" if check_hud else "_visual.npy"
    cache_path = cdir / f"{fh}{suffix}"
    cached = load_cached_npy(cache_path)
    if cached is not None:
        logger.info(f"Using cached visual signal ({len(cached)} bins)")
        return cached

    logger.info(f"Extracting visual signal (motion + scene detection, hud_check={check_hud})...")

    # Component 1: Motion energy (and optional HUD)
    motion, hud = _extract_motion_and_hud(video_path, check_hud=check_hud)
    if len(motion) == 0:
        logger.warning("No motion data extracted")
        return None

    if check_hud and hud is not None:
        motion = motion * hud

    # Component 2: Scene-change density
    scenes = _extract_scene_scores(video_path, threshold)
    n_bins = len(motion)
    scene_signal = np.zeros(n_bins, dtype=np.float32)
    for ts, score in scenes:
        idx = int(ts / STEP)
        if 0 <= idx < n_bins:
            scene_signal[idx] += score

    # Smooth scene signal (bursts of scene changes = exciting)
    scene_sm = smooth(scene_signal, 5.0)

    # Normalise each
    motion_norm = percentile_norm(smooth(motion, 4.0))
    scene_norm = percentile_norm(scene_sm) if scene_sm.max() > 1e-9 else np.zeros_like(scene_sm)

    # Combine: motion 0.6, scene-change bursts 0.4
    combined = 0.6 * motion_norm + 0.4 * scene_norm
    result = combined.astype(np.float32)

    save_cache_npy(cache_path, result)
    logger.info(f"Visual signal extracted: {n_bins} bins, {len(scenes)} scene changes")
    return result
