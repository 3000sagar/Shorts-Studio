#!/usr/bin/env python3
"""
Find the high-energy moments in a long gameplay recording and (optionally)
cut them into vertical 9:16 preview clips.

Signals used (no commentary needed):
  - audio loudness  -> combat hits, explosions, music swells
  - frame motion    -> fast action, camera whips, set pieces
  - HUD presence    -> minimap visible = real gameplay; no minimap = cutscene
                       (cutscenes have rapid cuts + loud audio and otherwise
                       outscore real gameplay; this demotes them)

Usage:
  python moments.py gameplay.mp4                 # find moments, write candidates.json
  python moments.py gameplay.mp4 --cut           # also cut 9:16 clips into ./out/clips
  python moments.py gameplay.mp4 -n 15 --min-len 20 --max-len 40 --cut
  python moments.py gameplay.mp4 --no-hud-filter # turn the cutscene penalty off

Requires: ffmpeg + ffprobe on PATH, numpy.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

STEP = 0.5  # seconds per analysis bin

# Minimap location as a fraction of the (16:9) game frame: x0, x1, y0, y1.
# Tuned on Spider-Man 2 PC at 16:9. If you change game or HUD scale, change this.
HUD_BOX = (0.83, 0.98, 0.80, 0.96)
HUD_BLUE_FRAC = 0.12  # fraction of "map blue" pixels in HUD_BOX that counts as HUD present
HUD_FLOOR = 0.2       # score multiplier when no HUD (1.0 when HUD is fully present)


def probe_duration(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nw=1:nk=1", str(path)],
        capture_output=True, text=True, check=True,
    )
    return float(out.stdout.strip())


def audio_loudness(path, step=STEP):
    """RMS loudness per `step` seconds."""
    sr = 16000
    win = int(sr * step)
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1",
           "-ar", str(sr), "-f", "s16le", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    vals, buf = [], b""
    while True:
        chunk = proc.stdout.read(win * 2 * 200)
        if not chunk:
            break
        buf += chunk
        n = len(buf) // (win * 2)
        if n:
            arr = np.frombuffer(buf[: n * win * 2], dtype=np.int16).astype(np.float32) / 32768.0
            vals.append(np.sqrt((arr.reshape(n, win) ** 2).mean(axis=1)))
            buf = buf[n * win * 2:]
    proc.wait()
    return np.concatenate(vals) if vals else np.zeros(0)


def motion_and_hud(path, step=STEP):
    """One pass over tiny RGB frames -> (motion energy, minimap-blue fraction) per bin."""
    w, h = 160, 90
    fsz = w * h * 3
    x0, x1 = int(HUD_BOX[0] * w), int(HUD_BOX[1] * w)
    y0, y1 = int(HUD_BOX[2] * h), int(HUD_BOX[3] * h)
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-an",
           "-vf", f"fps={1 / step},scale={w}:{h}", "-pix_fmt", "rgb24",
           "-f", "rawvideo", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    motion, blue, prev, buf = [], [], None, b""
    while True:
        chunk = proc.stdout.read(fsz * 300)
        if not chunk:
            break
        buf += chunk
        n = len(buf) // fsz
        if not n:
            continue
        rgb = np.frombuffer(buf[: n * fsz], dtype=np.uint8).reshape(n, h, w, 3)
        buf = buf[n * fsz:]

        gray = rgb.mean(axis=3).reshape(n, -1).astype(np.float32)
        seq = gray if prev is None else np.vstack([prev[None], gray])
        d = np.abs(np.diff(seq, axis=0)).mean(axis=1)
        if prev is None:
            d = np.concatenate([[0.0], d])
        motion.append(d)
        prev = gray[-1]

        box = rgb[:, y0:y1, x0:x1].astype(np.int16)
        r, g, b = box[..., 0], box[..., 1], box[..., 2]
        mask = (b > 110) & (b > r + 50) & (b > g + 10)
        blue.append(mask.mean(axis=(1, 2)))
    proc.wait()
    if not motion:
        return np.zeros(0), np.zeros(0)
    return np.concatenate(motion), np.concatenate(blue)


def zscore(x):
    s = x.std()
    return (x - x.mean()) / (s if s > 1e-9 else 1.0)


def smooth(x, seconds, step=STEP):
    k = max(1, int(seconds / step))
    return np.convolve(x, np.ones(k) / k, mode="same")


def fmt(t):
    t = int(t)
    return f"{t // 3600:02d}:{(t % 3600) // 60:02d}:{t % 60:02d}"


def pick_moments(score, loud, motion, hud, duration, n, min_len, max_len, min_gap):
    work = score.copy()
    picks = []
    gap_bins = int(min_gap / STEP)
    edge = int(15 / STEP)  # ignore the first/last 15s (menus, loading, stop-recording)
    work[:edge] = -np.inf
    work[-edge:] = -np.inf

    while len(picks) < n:
        i = int(np.argmax(work))
        if not np.isfinite(work[i]) or work[i] < 0.4:  # not interesting enough
            break
        peak = score[i]
        # grow the window while the score stays above half the peak
        lo = hi = i
        thresh = peak * 0.5
        while lo > 0 and score[lo - 1] > thresh and (i - lo) * STEP < max_len * 0.6:
            lo -= 1
        while hi < len(score) - 1 and score[hi + 1] > thresh and (hi - i) * STEP < max_len * 0.4:
            hi += 1
        start = max(0.0, lo * STEP - 3.0)   # lead-in
        end = min(duration, hi * STEP + 2.0)  # tail
        # enforce length bounds around the peak
        length = end - start
        if length < min_len:
            extra = min_len - length
            start = max(0.0, start - extra * 0.6)
            end = min(duration, end + extra * 0.4)
        if end - start > max_len:
            start = max(0.0, i * STEP - max_len * 0.6)
            end = min(duration, start + max_len)
        a, b = int(start / STEP), max(int(start / STEP) + 1, int(end / STEP))
        picks.append({
            "start": round(start, 1),
            "end": round(end, 1),
            "length": round(end - start, 1),
            "timestamp": f"{fmt(start)} - {fmt(end)}",
            "score": round(float(peak), 2),
            "loudness_z": round(float(loud[i]), 2),
            "motion_z": round(float(motion[i]), 2),
            "hud": round(float(hud[a:b].mean()), 2),
        })
        work[max(0, i - gap_bins): i + gap_bins + 1] = -np.inf
    picks.sort(key=lambda p: p["score"], reverse=True)
    for rank, p in enumerate(picks, 1):
        p["rank"] = rank
    return picks


def cut_clip(video, start, length, out_path):
    # blurred, zoomed copy fills the 9:16 frame; sharp gameplay sits centered on top
    vf = ("split[a][b];"
          "[a]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,boxblur=25:5[bg];"
          "[b]scale=1080:-2[fg];"
          "[bg][fg]overlay=(W-w)/2:(H-h)/2")
    cmd = ["ffmpeg", "-v", "error", "-y", "-ss", str(start), "-i", str(video),
           "-t", str(length), "-vf", vf, "-r", "30",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(out_path)]
    subprocess.run(cmd, check=True)


def analyse(video, use_hud=True):
    """Return per-bin (loud_z, motion_z, hud, score) for a video file."""
    loud = audio_loudness(video)
    motion, blue = motion_and_hud(video)
    n = min(len(loud), len(motion), len(blue))
    if n == 0:
        sys.exit("Could not read audio/video from the file.")
    loud, motion, blue = loud[:n], motion[:n], blue[:n]

    hud = (blue > HUD_BLUE_FRAC).astype(np.float32)
    loud_z = np.clip(zscore(smooth(loud, 4)), -2, 4)
    motion_z = np.clip(zscore(smooth(motion, 4)), -2, 4)
    score = smooth(0.55 * loud_z + 0.45 * motion_z, 3)
    if use_hud:
        score = score * (HUD_FLOOR + (1 - HUD_FLOOR) * smooth(hud, 2))
    return loud_z, motion_z, hud, score


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("-n", type=int, default=12, help="max candidate clips (default 12)")
    ap.add_argument("--min-len", type=float, default=20)
    ap.add_argument("--max-len", type=float, default=45)
    ap.add_argument("--min-gap", type=float, default=45, help="min seconds between clip peaks")
    ap.add_argument("--out", default="out")
    ap.add_argument("--cut", action="store_true", help="also render 9:16 clips")
    ap.add_argument("--no-hud-filter", action="store_true", help="don't demote cutscenes/no-HUD sections")
    args = ap.parse_args()

    video = Path(args.video)
    if not video.exists():
        sys.exit(f"File not found: {video}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    duration = probe_duration(video)
    print(f"Video length: {fmt(duration)}  |  analysing audio + video (slow part, be patient)...")
    loud_z, motion_z, hud, score = analyse(video, use_hud=not args.no_hud_filter)

    picks = pick_moments(score, loud_z, motion_z, hud, duration, args.n,
                         args.min_len, args.max_len, args.min_gap)
    (out / "candidates.json").write_text(json.dumps(picks, indent=2))

    print(f"\nTop {len(picks)} moments (best first):")
    for p in picks:
        note = "" if p["hud"] >= 0.5 else "   <- no HUD: cutscene or special mission, check it"
        print(f"  #{p['rank']:<2} {p['timestamp']}  ({p['length']:>4}s)  score {p['score']}  hud {p['hud']}{note}")

    if args.cut:
        clips = out / "clips"
        clips.mkdir(exist_ok=True)
        for p in picks:
            dest = clips / f"clip_{p['rank']:02d}.mp4"
            print(f"Cutting {dest.name} ...")
            cut_clip(video, p["start"], p["length"], dest)
        print(f"\nClips written to {clips}/")
    print(f"Candidates saved to {out / 'candidates.json'}")


if __name__ == "__main__":
    main()