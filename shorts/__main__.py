"""
CLI entry point: python -m shorts pick <url|file> --top 10 --render
                 python -m shorts eval --labels labels.csv
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from .config import load_config, load_env, get_signal_weights
from .utils import check_ffmpeg, probe_duration, fmt_time, cache_dir

PROJECT_ROOT = Path(__file__).resolve().parent.parent

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("shorts")


def cmd_pick(args: argparse.Namespace) -> None:
    """Main pick command: find moments and optionally render clips."""
    check_ffmpeg()

    cfg = load_config(Path(args.config) if args.config else None)
    env = load_env()

    # Override top_n from CLI
    if args.top:
        cfg.setdefault("picking", {})["top_n"] = args.top

    if getattr(args, "hud_check", False):
        cfg.setdefault("signals", {}).setdefault("visual", {})["hud_check"] = True

    source = args.source
    croot = cache_dir(PROJECT_ROOT)

    # ---------------------------------------------------------------
    # Step 1: Get the video file (download if URL)
    # ---------------------------------------------------------------
    from .download import download_video, is_url, extract_heatmap, extract_live_chat

    video_path, info = download_video(source, croot)
    duration = probe_duration(video_path)
    logger.info(f"Video: {video_path.name}  Duration: {fmt_time(duration)}")

    # ---------------------------------------------------------------
    # Step 2: Extract all signals
    # ---------------------------------------------------------------
    from .signals.heatmap import extract_heatmap_signal
    from .signals.chat import extract_chat_signal
    from .signals.audio import extract_audio_signal
    from .signals.transcript import extract_transcript_signal, transcribe
    from .signals.visual import extract_visual_signal

    signals: dict[str, 'np.ndarray'] = {}
    audio_rms = None

    # Heatmap
    heatmap_data = extract_heatmap(info)
    heatmap_sig = extract_heatmap_signal(heatmap_data, duration)
    if heatmap_sig is not None:
        signals["heatmap"] = heatmap_sig

    # Chat
    chat_path = extract_live_chat(info, croot, source) if is_url(source) else None
    chat_sig = extract_chat_signal(chat_path, duration)
    if chat_sig is not None:
        signals["chat_rate"] = chat_sig

    # Audio
    audio_sig = extract_audio_signal(video_path, cfg, PROJECT_ROOT)
    if audio_sig is not None:
        signals["audio"] = audio_sig
        # Also get raw RMS for boundary snapping
        from .signals.audio import _extract_pcm, _rms_per_bin
        pcm = _extract_pcm(video_path)
        if len(pcm) > 0:
            audio_rms = _rms_per_bin(pcm)

    # Transcript
    words = transcribe(
        video_path,
        env.get("WHISPER_MODEL", "small"),
        env.get("WHISPER_DEVICE", "auto"),
        PROJECT_ROOT,
    )
    trans_sig = extract_transcript_signal(words, duration, cfg)
    if trans_sig is not None:
        signals["transcript"] = trans_sig

    # Visual
    visual_sig = extract_visual_signal(video_path, cfg, PROJECT_ROOT)
    if visual_sig is not None:
        signals["visual"] = visual_sig

    logger.info(f"Signals available: {list(signals.keys())}")
    if not signals:
        sys.exit("ERROR: No signals could be extracted. Check the video file.")

    # ---------------------------------------------------------------
    # Step 3: Combine signals and pick peaks
    # ---------------------------------------------------------------
    from .picker import combine_signals, pick_peaks, build_candidates, generate_preview_strip
    import numpy as np

    weights = get_signal_weights(cfg, set(signals.keys()))
    logger.info(f"Signal weights (renormalised): {json.dumps({k: round(v, 3) for k, v in weights.items()})}")

    combined = combine_signals(signals, weights, duration)
    peaks = pick_peaks(combined, duration, cfg)
    logger.info(f"Found {len(peaks)} raw peaks")

    candidates = build_candidates(
        peaks, combined, signals, words, audio_rms, duration, cfg
    )
    logger.info(f"Built {len(candidates)} candidates after boundary snapping")

    # ---------------------------------------------------------------
    # Step 4: Optional LLM re-ranking
    # ---------------------------------------------------------------
    groq_key = env.get("GROQ_API_KEY")
    groq_model = env.get("GROQ_MODEL")

    if groq_key and not groq_key.strip():
        groq_key = None
        logger.info("GROQ_API_KEY is empty — running signal-only mode")

    from .signals.llm_rerank import rerank_candidates
    candidates = rerank_candidates(candidates, groq_key, groq_model, cfg)

    # ---------------------------------------------------------------
    # Step 5: Output
    # ---------------------------------------------------------------
    out_dir = PROJECT_ROOT / cfg.get("output", {}).get("dir", "out")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save candidates.json
    candidates_path = out_dir / "candidates.json"
    candidates_path.write_text(
        json.dumps(candidates, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    logger.info(f"Saved {len(candidates)} candidates to {candidates_path}")

    # Print summary
    print(f"\n{'='*60}")
    print(f"Top {len(candidates)} moments (best first):")
    print(f"{'='*60}")
    for c in candidates:
        hook = "🪝" if c.get("has_hook") else "⚠️"
        path_info = c.get("rerank_path", "signal_only")
        print(
            f"  #{c['rank']:<2} {c['timestamp']}  "
            f"({c['length']:>5.1f}s)  score={c['total_score']:.3f}  "
            f"{hook}  [{path_info}]"
        )
        snippet = c.get("transcript_snippet", "")
        if snippet and snippet != "(no speech)":
            print(f"       \"{snippet[:80]}...\"" if len(snippet) > 80 else f"       \"{snippet}\"")
    print()

    # Generate preview strips
    preview_dir = out_dir / "previews"
    preview_dir.mkdir(parents=True, exist_ok=True)
    n_frames = cfg.get("output", {}).get("preview_frames", 6)
    for c in candidates:
        rank = c.get("rank", 0)
        preview_path = preview_dir / f"preview_{rank:02d}.jpg"
        ok = generate_preview_strip(video_path, c["start"], c["end"], n_frames, preview_path)
        if ok:
            c["preview"] = str(preview_path)

    # Re-save with preview paths
    candidates_path.write_text(
        json.dumps(candidates, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # ---------------------------------------------------------------
    # Step 6: Optional rendering
    # ---------------------------------------------------------------
    if args.render:
        from .render import render_candidates as do_render

        clips_dir = out_dir / cfg.get("output", {}).get("clips_dir", "clips")
        rendered = do_render(candidates, video_path, clips_dir, args.top or 10)
        if rendered:
            logger.info(f"Rendered {len(rendered)} clips to {clips_dir}")
        else:
            logger.warning("No clips rendered — gameclip.py may be missing")

    logger.info("Done.")


def cmd_eval(args: argparse.Namespace) -> None:
    """Evaluation command: compare candidates against ground-truth labels."""
    from .evaluate import load_labels, evaluate, compare_llm_ablation, format_eval_report

    cfg = load_config(Path(args.config) if args.config else None)
    labels_path = Path(args.labels)
    labels = load_labels(labels_path)

    if not labels:
        sys.exit(f"No labels found in {labels_path}")

    # Load candidates
    out_dir = PROJECT_ROOT / cfg.get("output", {}).get("dir", "out")
    cand_path = out_dir / "candidates.json"
    if not cand_path.exists():
        sys.exit(f"No candidates.json found at {cand_path}. Run 'pick' first.")

    candidates = json.loads(cand_path.read_text(encoding="utf-8"))
    video_name = args.video or labels[0]["video"]

    has_groq = any(c.get("rerank_path") == "groq_llm" for c in candidates)
    if has_groq or getattr(args, "ablation", False):
        sig_result, llm_result = compare_llm_ablation(candidates, labels, video_name, args.k)
        report = format_eval_report(sig_result, llm_eval=llm_result)
    else:
        result = evaluate(candidates, labels, video_name, args.k)
        report = format_eval_report(result)

    print(report)

    # Save report
    report_path = out_dir / "eval_report.txt"
    report_path.write_text(report, encoding="utf-8")
    logger.info(f"Evaluation report saved to {report_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="shorts",
        description="Gameplay Short Generator — find the best moments and cut them.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # pick command
    pick_p = sub.add_parser("pick", help="Find moments and optionally render clips")
    pick_p.add_argument("source", help="YouTube URL or local video file path")
    pick_p.add_argument("--top", type=int, default=None, help="Number of clips (default from config)")
    pick_p.add_argument("--render", action="store_true", help="Render clips via gameclip.py")
    pick_p.add_argument("--hud-check", action="store_true", default=False, help="Enable Spider-Man 2 HUD minimap check (off by default)")
    pick_p.add_argument("--config", default=None, help="Path to config.yaml")

    # eval command
    eval_p = sub.add_parser("eval", help="Evaluate candidates against ground-truth labels")
    eval_p.add_argument("--labels", default="labels.csv", help="Path to labels CSV")
    eval_p.add_argument("--video", default=None, help="Video name to filter labels by")
    eval_p.add_argument("--k", type=int, default=10, help="K for precision@K")
    eval_p.add_argument("--ablation", action="store_true", default=False, help="Include ablation report")
    eval_p.add_argument("--config", default=None, help="Path to config.yaml")

    args = parser.parse_args()

    if args.command == "pick":
        cmd_pick(args)
    elif args.command == "eval":
        cmd_eval(args)


if __name__ == "__main__":
    main()
