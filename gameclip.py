#!/usr/bin/env python3
"""
gameclip.py - turn a stream VOD segment into a 1080x1920 Short:

    gameplay on top | streamer cam below | captions on the seam

Default caption look (LOCKED v1, 2026-11-15): plain white letters, no outline, a
soft white glow (GLOW=0.6), and each word grows in from small (POP_FROM=50 ->
100% over POP_MS=130) the moment it is spoken while the words around it stay put.
(--fill gradient makes the letters run white -> the gameplay's dominant colour;
that colour is decided once per phrase, never per frame, so it can't flicker.)

Needs: ffmpeg (built with libass), python3, numpy.
Optional: faster-whisper (only for --transcribe).

Example:
    python gameclip.py -i vod.mp4 -o short.mp4 \
        --game 0:0:1920:1080 --cam 1450:780:470:300 \
        --words words.json --start 120 --dur 45
"""
from __future__ import annotations

import argparse
import colorsys
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

W, H = 1080, 1920           # output size
FALLBACK_HUE = 28.0         # orange, used until the footage gives a real colour
STRIPES = 10                # vertical bands used to fake the gradient fill
GLOW = 0.6                  # gradient style: glow size multiplier (1.0 = the old, stronger glow)
POP_FROM = 50               # each word starts at this % of its size...
POP_MS = 130                # ...and grows to 100% over this many ms (ease-out)
FADE_MS = 70                # alpha fade-in during the first part of that growth


def die(msg: str):
    print(f"error: {msg}", file=sys.stderr)
    sys.exit(1)


def run(cmd, cwd=None):
    p = subprocess.run(cmd, cwd=cwd, capture_output=True)
    if p.returncode != 0:
        tail = p.stderr.decode(errors="replace")[-1500:]
        die(f"command failed: {' '.join(str(c) for c in cmd[:2])} ...\n{tail}")
    return p


def parse_rect(s: str, name: str):
    try:
        x, y, w, h = (int(v) for v in s.split(":"))
        assert w > 0 and h > 0
        return x, y, w, h
    except Exception:
        die(f"--{name} must look like x:y:w:h (pixels in the source video)")


def probe(path: str):
    p = run(["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=width,height:format=duration",
             "-of", "json", path])
    d = json.loads(p.stdout)
    return d["streams"][0]["width"], d["streams"][0]["height"], float(d["format"]["duration"])


# --------------------------------------------------------------------------
# words
# --------------------------------------------------------------------------
def load_words(path: str, ms: bool, start: float, dur: float):
    """Word timings from a JSON file. Accepted shapes:
         [{"word": "hi", "start": 1.2, "end": 1.5}, ...]     ("text" also works)
         {"words": [...]}  or  {"segments": [{"words": [...]}]}   (Whisper style)
       Times are relative to the START OF THE INPUT VIDEO; --start is subtracted.
    """
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        if "words" in data:
            data = data["words"]
        elif "segments" in data:
            data = [w for s in data["segments"] for w in s.get("words", [])]
        else:
            die("words JSON: expected a list, or an object with 'words' or 'segments'")
    k = 0.001 if ms else 1.0
    out = []
    for w in data:
        t = w.get("word", w.get("text"))
        s, e = w.get("start"), w.get("end")
        if t is None or s is None or e is None:
            continue
        s = float(s) * k - start
        e = float(e) * k - start
        if e <= 0 or s >= dur:
            continue
        s = max(s, 0.0)
        e = min(e, dur)
        if e <= s:
            e = min(dur, s + 0.08)
        if e > s:
            out.append(dict(raw=str(t).strip(), s=s, e=e))
    return out


def align_hook_boundaries_to_words(words, hook_start: float, hook_end: float,
                                   total_duration: float) -> tuple[float, float]:
    """Keep a hook boundary from splitting a spoken word in the final ASR pass."""
    for word in words:
        start, end = float(word["s"]), float(word["e"])
        if start < hook_start < end:
            hook_start = start
        if start < hook_end < end:
            hook_end = end
    return max(0.0, hook_start), min(total_duration, hook_end)


def reorder_words_for_hook(words, total_duration: float, hook_start: float, hook_end: float):
    """Move hook words to the first segment and remap all remaining word times."""
    segments = [(hook_start, hook_end), (0.0, hook_start), (hook_end, total_duration)]
    offsets = []
    cursor = 0.0
    for seg_start, seg_end in segments:
        offsets.append(cursor)
        cursor += seg_end - seg_start

    mapped = []
    for word in words:
        word_start, word_end = float(word["s"]), float(word["e"])
        for (seg_start, seg_end), offset in zip(segments, offsets):
            overlap_start = max(word_start, seg_start)
            overlap_end = min(word_end, seg_end)
            if overlap_end <= overlap_start:
                continue
            item = dict(word)
            item["s"] = round(offset + overlap_start - seg_start, 4)
            item["e"] = round(offset + overlap_end - seg_start, 4)
            mapped.append(item)
    return sorted(mapped, key=lambda word: (word["s"], word["e"]))


def transcribe(src: str, start: float, dur: float, model_name: str, lang, work: str):
    try:
        from shorts.cuda_runtime import configure_cuda_dll_path
        cuda_dll_dir = configure_cuda_dll_path()
        if cuda_dll_dir:
            print(f"Using CUDA libraries from {cuda_dll_dir}")
    except ImportError:
        pass
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        die("faster-whisper is not installed. Run: pip install faster-whisper "
            "(or pass your own timings with --words words.json)")
    wav = os.path.join(work, "audio.wav")
    run(["ffmpeg", "-y", "-v", "error", "-ss", str(start), "-t", str(dur), "-i", src,
         "-vn", "-ac", "1", "-ar", "16000", wav])
    model = WhisperModel(model_name, device="auto", compute_type="auto")
    segs, _ = model.transcribe(wav, language=lang, word_timestamps=True, vad_filter=True)
    out = []
    for sg in segs:
        for w in sg.words or []:
            out.append(dict(raw=w.word.strip(), s=float(w.start), e=float(w.end)))
    if not out:
        die("transcription returned no words")
    return out        # already relative to the clip


def clean(t: str) -> str:
    t = t.strip().strip('"“”()[]').upper().replace("{", "(").replace("}", ")")
    return t.rstrip(".,;:।॥")       # keep ? and !


def make_phrases(words, max_words: int, max_chars: int, gap: float):
    groups, cur = [], []
    for w in words:
        txt = clean(w["raw"])
        if not txt:
            continue
        w = dict(w, text=txt, eos=w["raw"].rstrip('"”)').endswith((".", "!", "?", "।", "॥")))
        if cur:
            chars = len(" ".join(x["text"] for x in cur)) + 1 + len(txt)
            if (len(cur) >= max_words or w["s"] - cur[-1]["e"] > gap
                    or chars > max_chars or cur[-1]["eos"]):
                groups.append(cur)
                cur = []
        cur.append(w)
    if cur:
        groups.append(cur)
    out = []
    for i, g in enumerate(groups):
        s = g[0]["s"]
        e = max(g[-1]["e"] + 0.25, s + 0.35)          # hold the finished phrase briefly
        if i + 1 < len(groups):
            e = min(e, groups[i + 1][0]["s"])          # ...but never over the next one
        out.append(dict(s=s, e=max(e, s + 0.1),
                        text=" ".join(w["text"] for w in g),
                        words=[(w["text"], w["s"]) for w in g]))
    return out


# --------------------------------------------------------------------------
# colour
# --------------------------------------------------------------------------
def rgb_to_hsv(a):
    """a: float array (...,3) in 0..1 -> hue(deg), sat, val"""
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    mx, mn = a.max(-1), a.min(-1)
    d = mx - mn
    h = np.zeros_like(mx)
    m = d > 1e-6
    rc = (mx == r) & m
    gc = (mx == g) & m & ~rc
    bc = m & ~rc & ~gc
    h[rc] = ((g - b)[rc] / d[rc]) % 6
    h[gc] = (b - r)[gc] / d[gc] + 2
    h[bc] = (r - g)[bc] / d[bc] + 4
    s = np.where(mx > 1e-6, d / np.maximum(mx, 1e-6), 0.0)
    return h * 60.0, s, mx


def hue_dist(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


def dominant_hue(frames):
    """Return (hue_deg, coverage) for a stack of small RGB frames, or None.

    Only vivid, reasonably bright pixels vote (so dark or grey backgrounds
    don't drown out the actual colour of the scene). coverage = share of ALL
    pixels that sit within 30 degrees of the winning hue."""
    h, s, v = rgb_to_hsv(frames.astype(np.float32) / 255.0)
    mask = (s > 0.30) & (v > 0.30)
    total = h.size
    if mask.sum() < 0.02 * total:
        return None
    hist, _ = np.histogram(h[mask], bins=72, range=(0, 360), weights=(s * v)[mask])
    k = np.array([1, 2, 3, 2, 1], dtype=float)
    k /= k.sum()
    ext = np.concatenate([hist[-2:], hist, hist[:2]])     # circular smoothing
    sm = np.convolve(ext, k, mode="valid")
    hue = (int(sm.argmax()) + 0.5) * 5.0
    dist = np.abs((h - hue + 180.0) % 360.0 - 180.0)
    cover = float(((dist < 30) & mask).sum()) / total
    return hue, cover


def ass_rgb(r, g, b):
    """r,g,b 0..1 -> ASS colour (BGR hex)"""
    return "&H%02X%02X%02X&" % (round(b * 255), round(g * 255), round(r * 255))


def ass_colour(hue, s, v):
    return ass_rgb(*colorsys.hsv_to_rgb((hue % 360) / 360.0, s, v))


def palette(hue):
    s = 0.60 if 200 <= hue <= 290 else 0.88     # blues/purples read dark, lighten them
    return ass_colour(hue, s, 1.0), ass_colour(hue, 1.0, 1.0), ass_colour(hue, 1.0, 0.22)


def smoothstep(e0, e1, x):
    t = min(max((x - e0) / (e1 - e0), 0.0), 1.0)
    return t * t * (3 - 2 * t)


def gradient_stops(hue, n=STRIPES):
    """n ASS colours, top -> bottom: pure white for the first ~15%, then easing
    into the vivid scene colour at the bottom."""
    s = 0.70 if 200 <= hue <= 290 else 0.95
    tr, tg, tb = colorsys.hsv_to_rgb((hue % 360) / 360.0, s, 1.0)
    out = []
    for i in range(n):
        m = smoothstep(0.15, 1.0, i / (n - 1))
        out.append(ass_rgb(1 + (tr - 1) * m, 1 + (tg - 1) * m, 1 + (tb - 1) * m))
    return out


def choose_colours(phrases, frames, fps, mode, fixed_hue, cover_thr, min_hold, switch_deg):
    """Attach a hue to every phrase. Colour changes only if the new hue differs
    by >= switch_deg AND the last change was >= min_hold seconds ago."""
    cur, last_change = fixed_hue, -1e9
    for p in phrases:
        if mode == "fixed":
            p["hue"], p["why"] = fixed_hue, "fixed"
            continue
        n = len(frames)
        i0 = min(int(p["s"] * fps), max(n - 1, 0))
        i1 = min(max(i0 + 1, int(np.ceil(p["e"] * fps))), n)
        samp = dominant_hue(frames[i0:i1]) if n else None
        why = "no vivid colour, kept previous"
        cand = cur
        if samp is not None:
            hue, cover = samp
            if mode == "complement" or (mode == "auto" and cover > cover_thr):
                cand, why = (hue + 180.0) % 360.0, f"scene hue {hue:.0f} covers {cover:.0%} -> complement"
            else:
                cand, why = hue, f"scene hue {hue:.0f} covers {cover:.0%} -> match"
        if cur is None:
            cur, last_change = (cand if cand is not None else FALLBACK_HUE), p["s"]
        elif cand is not None and hue_dist(cand, cur) >= switch_deg and p["s"] - last_change >= min_hold:
            cur, last_change = cand, p["s"]
        elif cand is not None and hue_dist(cand, cur) >= switch_deg:
            why += " (held: too soon)"
        p["hue"], p["why"] = cur, why
    return phrases


def sample_frames(src, start, dur, game_fc, fps=4):
    fc = f"{game_fc};[layout]fps={fps},scale=64:36[o]"
    p = run(["ffmpeg", "-v", "error", "-ss", str(start), "-t", str(dur), "-i", src,
             "-filter_complex", fc, "-map", "[o]", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
    n = len(p.stdout) // (64 * 36 * 3)
    if n == 0:
        return np.zeros((0, 36, 64, 3), np.uint8), fps
    return np.frombuffer(p.stdout[: n * 64 * 36 * 3], np.uint8).reshape(n, 36, 64, 3), fps


# --------------------------------------------------------------------------
# layout + captions
# --------------------------------------------------------------------------
def game_filter(game, top_h, fit, focus, input_video="[0:v]"):
    x, y, w, h = game
    base = f"{input_video}crop={w}:{h}:{x}:{y}"
    if fit == "cover":
        return (f"{base},scale={W}:{top_h}:force_original_aspect_ratio=increase,"
                f"crop={W}:{top_h}:(iw-{W})*{focus}:(ih-{top_h})/2[g]")
    return (f"{base},split[a][b];"
            f"[a]scale={W}:{top_h}:force_original_aspect_ratio=increase,crop={W}:{top_h},boxblur=24:3[bg];"
            f"[b]scale={W}:-2[fg];[bg][fg]overlay=(W-w)/2:(H-h)/2[g]")


def cam_filter(cam, bot_h, input_video="[0:v]"):
    x, y, w, h = cam
    return (f"{input_video}crop={w}:{h}:{x}:{y},scale={W}:{bot_h}:force_original_aspect_ratio=increase,"
            f"crop={W}:{bot_h}[c]")


def compose_layout_filter(layout, game, cam=None, top_h=1152, fit="cover", focus=0.5,
                          input_video="[0:v]", cam_input_video=None):
    """Build a vertical composition while preserving full-frame context when needed."""
    if layout == "gameplay_split":
        if cam is None:
            raise ValueError("gameplay_split requires a detected or manually selected facecam crop")
        gfc = game_filter(game, top_h, fit, focus, input_video)
        cfc = cam_filter(cam, H - top_h, cam_input_video or input_video)
        return f"{gfc};{cfc};[g][c]vstack=inputs=2[layout]"

    if layout not in {"portrait_focus", "full_frame", "screen_fit"}:
        raise ValueError(f"unsupported content layout: {layout}")

    if layout == "portrait_focus":
        # Fill the canvas with a portrait crop focused on the recurring face.
        return (f"{input_video}scale={W}:{H}:force_original_aspect_ratio=increase,"
                f"crop={W}:{H}:(iw-{W})*{max(0.0,min(1.0,float(focus)))}:(ih-{H})/2[layout]")

    # Wide or multi-subject sources remain intact in a readable foreground,
    # with a blurred, enlarged copy filling the portrait canvas behind it.
    return (f"{input_video}split[bg0][fg0];"
            f"[bg0]scale={W//2}:{H//2}:force_original_aspect_ratio=increase,"
            f"crop={W//2}:{H//2},boxblur=20:4,scale={W}:{H}[bg];"
            f"[fg0]scale={W}:{H}:force_original_aspect_ratio=decrease[fg];"
            f"[bg][fg]overlay=(W-w)/2:(H-h)/2[layout]")


def hook_reorder_filters(hook_start: float, hook_end: float, total_duration: float,
                         has_audio: bool, split_for_composition: bool = True) -> tuple[list[str], str | None]:
    """Build FFmpeg filters for hook-first, then chronological remainder."""
    segments = [(hook_start, hook_end), (0.0, hook_start), (hook_end, total_duration)]
    segments = [(start, end) for start, end in segments if end - start > 0.01]
    filters = [f"[0:v]split={len(segments)}" + "".join(f"[vin{i}]" for i in range(len(segments)))]
    video_labels = []
    audio_labels = []
    for i, (start, end) in enumerate(segments):
        filters.append(
            f"[vin{i}]trim=start={start:.4f}:end={end:.4f},setpts=PTS-STARTPTS[vseg{i}]"
        )
        video_labels.append(f"[vseg{i}]")
    filters.append("".join(video_labels) + f"concat=n={len(segments)}:v=1:a=0[vhook]")
    if split_for_composition:
        filters.append("[vhook]split=2[gsrc][csrc]")

    audio_map = None
    if has_audio:
        filters.append(f"[0:a]asplit={len(segments)}" + "".join(f"[ain{i}]" for i in range(len(segments))))
        for i, (start, end) in enumerate(segments):
            filters.append(
                f"[ain{i}]atrim=start={start:.4f}:end={end:.4f},asetpts=PTS-STARTPTS[aseg{i}]"
            )
            audio_labels.append(f"[aseg{i}]")
        filters.append("".join(audio_labels) + f"concat=n={len(segments)}:v=0:a=1[ahook]")
        audio_map = "[ahook]"
    return filters, audio_map


def ts(t: float) -> str:
    cs = int(round(t * 100))
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def ass_header(font, size, play_h=H):
    return [
        "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {W}", f"PlayResY: {play_h}",
        "WrapStyle: 2", "ScaledBorderAndShadow: yes", "",      # 2 = never wrap: one line per phrase
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
        "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Cap,{font},{size},&H00FFFFFF,&H000000FF,&H00000000,&H00000000,"
        "-1,-1,0,0,100,100,1,0,1,3,0,5,70,70,0,1", "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]


def calibrate(font, size, work, fonts_opt):
    """Render a probe line with the REAL font and measure it, so the gradient
    bands line up whatever font is used. Returns (top_off, bot_off, avg_char_w):
    glyph top/bottom as pixel offsets from the caption's y, and the average
    capital-letter width. Falls back to rough Poppins-like numbers."""
    txt = "BCDEGHKLMNOPRSTUY"
    fallback = (-round(size * 0.25), round(size * 0.25), size * 0.34)
    lines = ass_header(font, size)
    lines.append(f"Dialogue: 0,0:00:00.00,0:00:05.00,Cap,,0,0,0,,"
                 + r"{\an5\pos(" + f"{W // 2},{H // 2})" + r"\1c&HFFFFFF&\bord0\shad0}" + txt)
    with open(os.path.join(work, "probe.ass"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    p = subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"color=c=black:s={W}x{H}:d=1:r=1",
         "-vf", "ass=probe.ass" + fonts_opt, "-frames:v", "1", "-pix_fmt", "gray",
         "-f", "rawvideo", "-"], cwd=work, capture_output=True)
    if p.returncode != 0 or len(p.stdout) != W * H:
        return fallback
    ys, xs = np.where(np.frombuffer(p.stdout, np.uint8).reshape(H, W) > 128)
    if len(ys) == 0:
        return fallback
    return (int(ys.min()) - H // 2, int(ys.max()) - H // 2, (xs.max() - xs.min() + 1) / len(txt))


def measure_layout(phrases, font, size, work, fonts_opt, cal, chunk=120):
    """Give every phrase p["xs"]: for each word, the x where it must be anchored
    when drawn ALONE so that it lands exactly where it sits inside the full phrase.

    This lets every word be its own caption element that grows from its own
    centre without pushing its neighbours around. The positions come from
    libass itself (thin probe renders), so any font works:
      - "full" probe: whole phrase laid out, only word k visible -> where it sits
      - "lone" probe: word k alone at a known anchor -> how its ink sits around it
    """
    PH = 220
    cy = PH // 2
    jobs = []
    for pi, p in enumerate(phrases):
        for k in range(len(p["words"])):
            parts = ["{" + (r"\1a&H00&" if j == k else r"\1a&HFF&") + "}" + w
                     for j, (w, _) in enumerate(p["words"])]
            jobs.append((("full", pi, k), " ".join(parts)))
    for w in sorted({w for p in phrases for w, _ in p["words"]}):
        jobs.append((("lone", w), w))

    base = r"{\an5\pos(" + f"{W // 2},{cy})" + r"\1c&HFFFFFF&\bord0\shad0\blur0}"
    centres = {}
    for c0 in range(0, len(jobs), chunk):
        part = jobs[c0:c0 + chunk]
        lines = ass_header(font, size, PH)
        for i, (_, text) in enumerate(part):
            lines.append(f"Dialogue: 0,{ts(i)},{ts(i + 1)},Cap,,0,0,0,,{base}{text}")
        with open(os.path.join(work, "layout.ass"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        r = subprocess.run(
            ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"color=c=black:s={W}x{PH}:d={len(part)}:r=1",
             "-vf", "ass=layout.ass" + fonts_opt, "-frames:v", str(len(part)),
             "-pix_fmt", "gray", "-f", "rawvideo", "-"], cwd=work, capture_output=True)
        if r.returncode != 0 or len(r.stdout) != len(part) * W * PH:
            continue
        for i, (key, _) in enumerate(part):
            fr = np.frombuffer(r.stdout, np.uint8, count=W * PH, offset=i * W * PH).reshape(PH, W)
            cols = np.where((fr > 128).any(axis=0))[0]
            if len(cols):
                centres[key] = (cols.min() + cols.max()) / 2.0

    avg, missing = cal[2], 0
    for pi, p in enumerate(phrases):
        xs = []
        for k, (w, _) in enumerate(p["words"]):
            f, a = centres.get(("full", pi, k)), centres.get(("lone", w))
            if f is None or a is None:               # rough fallback from average letter width
                missing += 1
                widths = [len(x) * avg for x, _ in p["words"]]
                space = avg * 0.5
                left = W / 2 - (sum(widths) + space * (len(widths) - 1)) / 2 + sum(widths[:k]) + space * k
                xs.append(left + widths[k] / 2)
            else:
                xs.append(W / 2 + (f - a))
        p["xs"] = xs
    return missing


def write_ass(path, phrases, font, size, y, style, cal, glow_white=True, fill_white=True):
    top_off, bot_off, _ = cal
    pop = r"\fscx82\fscy82\t(0,110,\fscx112\fscy112)\t(110,210,\fscx100\fscy100)"
    gb, gblur = round(size * 0.14), round(size * 0.17)
    ob, oblur = round(size * 0.24), round(size * 0.30)       # wide halo
    ib, iblur = round(size * 0.11), round(size * 0.13)       # tight halo
    lines = ass_header(font, size)

    # band edges for the gradient (px), first/last band run to the frame edge
    y_top, y_bot = y + top_off, y + bot_off
    edges = [round(y_top + (y_bot - y_top) * i / STRIPES) for i in range(STRIPES + 1)]
    edges[0], edges[-1] = 0, H

    for p in phrases:
        t0, t1 = ts(p["s"]), ts(p["e"])
        txt = p["text"].replace("{", "(").replace("}", ")")
        head = r"{\an5\pos(" + f"{W // 2},{y}" + ")"

        if style == "gradient":
            deep, bright = (("&HFFFFFF&",) * 2 if glow_white else
                            (ass_colour(p["hue"], 1.0, 0.85), ass_colour(p["hue"], 0.80, 1.0)))

            stops = gradient_stops(p["hue"])
            grow = rf"\fscx{POP_FROM}\fscy{POP_FROM}\t(0,{POP_MS},0.55,\fscx100\fscy100)"

            # every word is its own element: appears when spoken at POP_FROM% size,
            # grows to 100% about its own centre, and stays until the phrase ends
            for k, (wtxt, ws) in enumerate(p["words"]):
                w0, w1 = ts(ws), ts(p["e"])
                wh = r"{\an5\pos(" + f"{p['xs'][k]:.1f},{y}" + ")" + grow

                def ev(layer, tags, a_from, a_to):
                    lines.append(f"Dialogue: {layer},{w0},{w1},Cap,,0,0,0,,{wh}{tags}{a_from}"
                                 + rf"\t(0,{FADE_MS},{a_to})" + "}" + wtxt)

                # 0/1: two-tone halo (white by default, scaled by GLOW), 2: the letters.
                # No dark outline. A white halo needs to be fainter than a coloured one,
                # or white letters melt into it.
                a_out, a_in = ((r"\1a&HB0&\3a&HB8&", r"\1a&H98&\3a&HA0&") if glow_white else
                               (r"\1a&H70&\3a&H90&", r"\1a&H40&\3a&H60&"))
                ev(0, r"\1c" + deep + r"\3c" + deep + rf"\bord{round(ob * GLOW)}\blur{round(oblur * GLOW)}",
                   r"\1a&HFF&\3a&HFF&", a_out)
                ev(1, r"\1c" + bright + r"\3c" + bright + rf"\bord{round(ib * GLOW)}\blur{round(iblur * GLOW)}",
                   r"\1a&HFF&\3a&HFF&", a_in)
                if fill_white:                                   # plain white letters, one layer
                    ev(2, r"\1c&HFFFFFF&\bord0\shad0", r"\1a&HFF&", r"\1a&H00&")
                else:                                            # gradient letters, clipped bands
                    for i, col in enumerate(stops):
                        ev(2, r"\1c" + col + r"\bord0\shad0" + rf"\clip(0,{edges[i]},{W},{edges[i + 1]})",
                           r"\1a&HFF&", r"\1a&H00&")
            continue

        fill, glow, edge = palette(p["hue"])
        head = r"{\an5\pos(" + f"{W // 2},{y}" + ")" + pop
        if glow_white:
            glow = "&HFFFFFF&"
        if style == "white-glow":
            deep, bright = (("&HFFFFFF&",) * 2 if glow_white else
                            (ass_colour(p["hue"], 1.0, 0.85), ass_colour(p["hue"], 0.80, 1.0)))
            outer = (head + r"\1c" + deep + r"\3c" + deep + r"\1a&H60&\3a&H78&"
                     + rf"\bord{ob}\blur{oblur}" + "}" + txt)
            inner = (head + r"\1c" + bright + r"\3c" + bright + r"\1a&H20&\3a&H40&"
                     + rf"\bord{ib}\blur{iblur}" + "}" + txt)
            main = head + r"\1c&HFFFFFF&\3c" + edge + r"\bord3\blur0.6\shad0}" + txt
            for layer, line in enumerate((outer, inner, main)):
                lines.append(f"Dialogue: {layer},{t0},{t1},Cap,,0,0,0,,{line}")
            continue

        g = (head + r"\1c" + glow + r"\3c" + glow + r"\1a&H40&\3a&H60&"
             + rf"\bord{gb}\blur{gblur}" + "}" + txt)
        m = head + r"\1c" + fill + r"\3c" + edge + r"\bord4\blur0.8\shad0}" + txt
        lines.append(f"Dialogue: 0,{t0},{t1},Cap,,0,0,0,,{g}")
        lines.append(f"Dialogue: 1,{t0},{t1},Cap,,0,0,0,,{m}")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-i", "--input", required=True, help="source video (stream VOD, 16:9 usually)")
    ap.add_argument("-o", "--out", required=True, help="output .mp4")
    ap.add_argument("--cam", help="streamer-cam rectangle in the source: x:y:w:h")
    ap.add_argument("--layout", choices=["gameplay_split", "portrait_focus", "full_frame", "screen_fit"],
                    default="gameplay_split", help="content-aware vertical composition")
    ap.add_argument("--focus-x", type=float, default=0.5, help="portrait crop focus, 0=left to 1=right")
    ap.add_argument("--game", help="gameplay rectangle in the source: x:y:w:h (default: whole frame)")
    ap.add_argument("--start", type=float, default=0.0, help="clip start, seconds into the source")
    ap.add_argument("--dur", type=float, help="clip length in seconds (default: to the end)")
    ap.add_argument("--hook-start", type=float, help="selected-clip offset for the cold-open hook")
    ap.add_argument("--hook-end", type=float, help="selected-clip offset where the cold-open hook ends")
    ap.add_argument("--top-h", type=int, default=1152, help="height of the gameplay panel (cam gets the rest)")
    ap.add_argument("--game-fit", choices=["cover", "contain"], default="cover",
                    help="cover: crop to fill the panel. contain: whole 16:9 frame over a blurred copy")
    ap.add_argument("--game-focus", type=float, default=0.5, help="cover mode: 0=left edge .. 1=right edge")
    src_grp = ap.add_mutually_exclusive_group(required=True)
    src_grp.add_argument("--words", help="word timings JSON (see load_words docstring)")
    src_grp.add_argument("--transcribe", action="store_true", help="transcribe with faster-whisper")
    ap.add_argument("--words-ms", action="store_true", help="--words times are in milliseconds")
    ap.add_argument("--model", default="small", help="faster-whisper model (default small)")
    ap.add_argument("--lang", default=None, help="language code, e.g. en (default: auto)")
    ap.add_argument("--max-words", type=int, default=3)
    ap.add_argument("--max-chars", type=int, default=18,
                    help="max characters per phrase (also capped so a phrase always fits on one line)")
    ap.add_argument("--gap", type=float, default=0.45, help="pause (s) that forces a new phrase")
    ap.add_argument("--font", default="Poppins", help="font family name (installed, or in --fontsdir)")
    ap.add_argument("--fontsdir", help="folder with .ttf/.otf files to use for captions")
    ap.add_argument("--fontsize", type=int, default=96)
    ap.add_argument("--caption-y", type=int, help="caption centre line in px from top (default: the seam)")
    ap.add_argument("--style", choices=["gradient", "white-glow", "color"], default="gradient",
                    help="gradient: words grow in one by one, letter fill set by --fill (default style)."
                         "white-glow: plain white letters, scene-coloured glow. "
                         "color: letters take the scene colour")
    ap.add_argument("--fill", choices=["white", "gradient"], default="white",
                    help="letter fill for --style gradient: plain white (default), or white -> scene colour")
    ap.add_argument("--glow", choices=["white", "scene"], default="white",
                    help="glow colour behind the text: always white (default), or the scene colour")
    ap.add_argument("--color-mode", choices=["auto", "match", "complement", "fixed"], default="auto",
                    help="match: caption takes the scene's hue. complement: opposite hue. "
                         "auto: match, but complement when one hue fills most of the panel (legibility)")
    ap.add_argument("--color", help="hex colour like #FF6A1A (required for --color-mode fixed)")
    ap.add_argument("--cover-threshold", type=float, default=0.45, help="auto mode: coverage above this -> complement")
    ap.add_argument("--min-hold", type=float, default=1.5, help="min seconds between colour changes")
    ap.add_argument("--switch-deg", type=float, default=35.0, help="min hue change that counts as a new colour")
    ap.add_argument("--crf", type=int, default=20)
    ap.add_argument("--keep", action="store_true", help="keep the temp folder (captions.ass etc.)")
    a = ap.parse_args()

    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        die("ffmpeg/ffprobe not found on PATH")
    src, out = os.path.abspath(a.input), os.path.abspath(a.out)
    if not os.path.isfile(src):
        die(f"input not found: {src}")
    sw, sh_, total = probe(src)
    cam = parse_rect(a.cam, "cam") if a.cam else None
    game = parse_rect(a.game, "game") if a.game else (0, 0, sw, sh_)
    if a.layout == "gameplay_split" and cam is None:
        die("gameplay_split needs --cam; choose another layout when there is no facecam")
    for nm, rect in (("cam", cam), ("game", game)):
        if rect is None:
            continue
        x, y, w, h = rect
        if x < 0 or y < 0 or x + w > sw or y + h > sh_:
            die(f"--{nm} rectangle {x}:{y}:{w}:{h} is outside the {sw}x{sh_} source")
    start = max(a.start, 0.0)
    dur = a.dur if a.dur else total - start
    if dur <= 0:
        die("--start is past the end of the video")
    has_hook = a.hook_start is not None or a.hook_end is not None
    if has_hook:
        if a.hook_start is None or a.hook_end is None:
            die("--hook-start and --hook-end must be supplied together")
        if not (0 <= a.hook_start < a.hook_end <= dur):
            die("hook offsets must be inside the selected clip")
        if a.hook_start <= 0.01:
            has_hook = False  # the chosen hook is already at the opening
    top_h = a.top_h - a.top_h % 2
    bot_h = H - top_h
    cap_y = a.caption_y if a.caption_y is not None else (top_h if a.layout == "gameplay_split" else 1710)

    work = tempfile.mkdtemp(prefix="gameclip_")
    try:
        fonts_opt = ""
        if a.fontsdir:
            fd = os.path.join(work, "fonts")
            os.makedirs(fd, exist_ok=True)
            for fn in os.listdir(a.fontsdir):
                if fn.lower().endswith((".ttf", ".otf")):
                    shutil.copy(os.path.join(a.fontsdir, fn), fd)
            fonts_opt = ":fontsdir=fonts"

        cal = calibrate(a.font, a.fontsize, work, fonts_opt)
        fit_chars = max(6, int(0.94 * (W - 140) / cal[2]))
        max_chars = min(a.max_chars, fit_chars)
        print(f"font check: glyph rows {cal[0]:+d}..{cal[1]:+d}px, ~{cal[2]:.0f}px per letter, "
              f"phrases capped at {max_chars} characters")

        if a.transcribe:
            words = transcribe(src, start, dur, a.model, a.lang, work)
        else:
            words = load_words(a.words, a.words_ms, start, dur)
        if has_hook:
            a.hook_start, a.hook_end = align_hook_boundaries_to_words(
                words, a.hook_start, a.hook_end, dur,
            )
            words = reorder_words_for_hook(words, dur, a.hook_start, a.hook_end)
        phrases = make_phrases(words, a.max_words, max_chars, a.gap)

        gfc = compose_layout_filter(a.layout, game, cam, top_h, a.game_fit, a.focus_x)
        # white letters + white glow never use the scene colour, so skip the colour analysis
        colour_unused = a.style == "gradient" and a.fill == "white" and a.glow == "white"
        mode, fixed_hue = a.color_mode, None
        if colour_unused:
            mode, fixed_hue = "fixed", FALLBACK_HUE
        elif mode == "fixed":
            if not a.color:
                die("--color-mode fixed needs --color #RRGGBB")
            hx = a.color.lstrip("#")
            r, g, b = (int(hx[i:i + 2], 16) / 255 for i in (0, 2, 4))
            fixed_hue = colorsys.rgb_to_hsv(r, g, b)[0] * 360
        if mode == "fixed":
            frames, fps = np.zeros((0, 36, 64, 3), np.uint8), 4
        else:
            frames, fps = sample_frames(src, start, dur, gfc)
            if has_hook and len(frames):
                h0 = min(len(frames), max(0, round(a.hook_start * fps)))
                h1 = min(len(frames), max(h0, round(a.hook_end * fps)))
                frames = np.concatenate((frames[h0:h1], frames[:h0], frames[h1:]), axis=0)
        choose_colours(phrases, frames, fps, mode, fixed_hue,
                       a.cover_threshold, a.min_hold, a.switch_deg)

        print(f"{len(phrases)} caption phrases:")
        for p in phrases:
            if colour_unused:
                print(f"  {p['s']:6.2f}-{p['e']:6.2f}s  {p['text']}")
            else:
                print(f"  {p['s']:6.2f}-{p['e']:6.2f}s  hue {p['hue']:5.0f}  {p['text']:<22} {p['why']}")

        if a.style == "gradient":
            missing = measure_layout(phrases, a.font, a.fontsize, work, fonts_opt, cal)
            print("word positions measured" + (f" ({missing} estimated)" if missing else ""))
        write_ass(os.path.join(work, "captions.ass"), phrases, a.font, a.fontsize, cap_y, a.style, cal,
                  glow_white=(a.glow == "white"), fill_white=(a.fill == "white"))

        game_input = "[0:v]"
        cam_input = "[0:v]"
        audio_map = "0:a?"
        prefix_filters = []
        if has_hook:
            probe_audio = subprocess.run(
                ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
                 "stream=index", "-of", "csv=p=0", src],
                capture_output=True, text=True,
            )
            has_audio = probe_audio.returncode == 0 and bool(probe_audio.stdout.strip())
            prefix_filters, reordered_audio = hook_reorder_filters(
                a.hook_start, a.hook_end, dur, has_audio,
                split_for_composition=(a.layout == "gameplay_split"),
            )
            if a.layout == "gameplay_split":
                game_input, cam_input = "[gsrc]", "[csrc]"
            else:
                game_input = cam_input = "[vhook]"
            audio_map = reordered_audio
        fc = ";".join(prefix_filters + [
            compose_layout_filter(
                a.layout, game, cam, top_h, a.game_fit, a.focus_x,
                game_input, cam_input,
            ),
            f"[layout]ass=captions.ass{fonts_opt}[v]",
        ])
        cmd = ["ffmpeg", "-y", "-v", "error", "-ss", str(start), "-t", str(dur), "-i", src,
               "-filter_complex", fc, "-map", "[v]"]
        if audio_map:
            cmd.extend(["-map", audio_map])
        cmd.extend([
               "-c:v", "libx264", "-preset", "veryfast", "-crf", str(a.crf), "-pix_fmt", "yuv420p",
               "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", out])
        run(cmd, cwd=work)          # cwd=work so 'captions.ass' needs no path escaping (Windows-safe)
        print(f"done -> {out}")
        if a.keep:
            print(f"temp files kept in {work}")
    finally:
        if not a.keep:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
