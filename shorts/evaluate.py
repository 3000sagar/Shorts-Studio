"""
Evaluation framework: precision@10, recall, per-signal ablation.
"""
from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger("shorts")


def load_labels(labels_path: Path) -> list[dict]:
    """
    Load ground-truth labels from CSV.
    Format: video,start,end
    """
    if not labels_path.exists():
        logger.warning(f"Labels file not found: {labels_path}")
        return []

    labels: list[dict] = []
    with open(labels_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                labels.append({
                    "video": row["video"].strip(),
                    "start": float(row["start"]),
                    "end": float(row["end"]),
                })
            except (KeyError, ValueError) as e:
                logger.warning(f"Invalid label row: {row} — {e}")
    return labels


def _overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    """Calculate overlap ratio (Jaccard-like) between two intervals."""
    inter_start = max(a_start, b_start)
    inter_end = min(a_end, b_end)
    intersection = max(0, inter_end - inter_start)
    union = max(a_end, b_end) - min(a_start, b_start)
    if union <= 0:
        return 0
    return intersection / union


def _is_match(cand: dict, label: dict, iou_threshold: float = 0.3) -> bool:
    """Check if a candidate matches a label (IoU >= threshold)."""
    return _overlap(cand["start"], cand["end"], label["start"], label["end"]) >= iou_threshold


def precision_at_k(candidates: list[dict], labels: list[dict], k: int = 10) -> float:
    """
    Precision@K: fraction of top-K candidates that match a ground-truth label.
    """
    if not labels or not candidates:
        return 0.0

    top_k = candidates[:k]
    hits = sum(1 for c in top_k if any(_is_match(c, l) for l in labels))
    return hits / len(top_k)


def recall(candidates: list[dict], labels: list[dict]) -> float:
    """
    Recall: fraction of ground-truth labels matched by any candidate.
    """
    if not labels:
        return 0.0

    matched = sum(1 for l in labels if any(_is_match(c, l) for c in candidates))
    return matched / len(labels)


def evaluate(
    candidates: list[dict],
    labels: list[dict],
    video_name: str,
    k: int = 10,
) -> dict:
    """
    Full evaluation for a single video.
    Returns dict with precision@k, recall, and per-candidate match info.
    """
    # Filter labels for this video
    video_labels = [l for l in labels if l["video"] == video_name]
    if not video_labels:
        # Try matching by basename without extension
        video_labels = [
            l for l in labels
            if Path(l["video"]).stem == Path(video_name).stem
        ]

    p_at_k = precision_at_k(candidates, video_labels, k)
    rec = recall(candidates, video_labels)

    # Per-candidate match info
    match_details = []
    for c in candidates[:k]:
        matches = [l for l in video_labels if _is_match(c, l)]
        match_details.append({
            "rank": c.get("rank", 0),
            "start": c["start"],
            "end": c["end"],
            "matched": len(matches) > 0,
            "matched_labels": [
                {"start": l["start"], "end": l["end"]} for l in matches
            ],
        })

    return {
        "video": video_name,
        "n_labels": len(video_labels),
        "n_candidates": len(candidates),
        f"precision@{k}": round(p_at_k, 4),
        "recall": round(rec, 4),
        "matches": match_details,
    }


def compare_llm_ablation(
    candidates: list[dict],
    labels: list[dict],
    video_name: str,
    k: int = 10,
) -> tuple[dict, dict]:
    """
    Compare ranking with Groq LLM vs ranking strictly by signal score.
    Returns (signal_only_eval, llm_eval).
    """
    llm_eval = evaluate(candidates, labels, video_name, k)

    # Sort strictly by baseline signal score
    sig_candidates = sorted(
        candidates,
        key=lambda c: sum(c.get("signal_scores", {}).values()),
        reverse=True,
    )
    re_ranked = []
    for rank, c in enumerate(sig_candidates, 1):
        item = dict(c)
        item["rank"] = rank
        re_ranked.append(item)

    sig_eval = evaluate(re_ranked, labels, video_name, k)
    return sig_eval, llm_eval


def ablation_study(
    video_path: Path,
    all_signals: dict[str, Any],
    words: list[dict],
    audio_rms: Any,
    duration: float,
    cfg: dict,
    labels: list[dict],
    video_name: str,
    k: int = 10,
) -> list[dict]:
    """
    Per-signal ablation: run the picker with each signal removed,
    measure precision@K and recall, and also test with/without LLM re-rank.
    
    Returns list of ablation result dicts.
    """
    from .picker import combine_signals, pick_peaks, build_candidates
    from .config import get_signal_weights

    results = []
    signal_names = list(all_signals.keys())

    # Full model (all signals, no LLM)
    weights = get_signal_weights(cfg, set(signal_names))
    full_score = combine_signals(all_signals, weights, duration)
    full_peaks = pick_peaks(full_score, duration, cfg)
    full_cands = build_candidates(
        full_peaks, full_score, all_signals, words, audio_rms, duration, cfg
    )
    full_eval = evaluate(full_cands, labels, video_name, k)
    results.append({
        "config": "all_signals",
        f"precision@{k}": full_eval[f"precision@{k}"],
        "recall": full_eval["recall"],
        "n_candidates": len(full_cands),
    })

    # Ablation: remove one signal at a time
    for remove_name in signal_names:
        remaining = {n: s for n, s in all_signals.items() if n != remove_name}
        if not remaining:
            continue
        abl_weights = get_signal_weights(cfg, set(remaining.keys()))
        abl_score = combine_signals(remaining, abl_weights, duration)
        abl_peaks = pick_peaks(abl_score, duration, cfg)
        abl_cands = build_candidates(
            abl_peaks, abl_score, remaining, words, audio_rms, duration, cfg
        )
        abl_eval = evaluate(abl_cands, labels, video_name, k)
        results.append({
            "config": f"without_{remove_name}",
            f"precision@{k}": abl_eval[f"precision@{k}"],
            "recall": abl_eval["recall"],
            "n_candidates": len(abl_cands),
        })

    return results


def format_eval_report(
    eval_result: dict,
    ablation_results: list[dict] | None = None,
    llm_eval: dict | None = None,
) -> str:
    """Format evaluation results as a human-readable report."""
    lines = [
        "=" * 60,
        "EVALUATION REPORT",
        "=" * 60,
        f"Video: {eval_result['video']}",
        f"Ground-truth labels: {eval_result['n_labels']}",
        f"Candidates generated: {eval_result['n_candidates']}",
        "",
    ]

    k = 10
    for key in eval_result:
        if key.startswith("precision@"):
            k = int(key.split("@")[1])
            break

    lines.append(f"Precision@{k}: {eval_result[f'precision@{k}']:.2%}")
    lines.append(f"Recall:       {eval_result['recall']:.2%}")
    lines.append("")

    # Match details
    lines.append(f"Top-{k} candidate matches:")
    for m in eval_result.get("matches", []):
        status = "✓ HIT" if m["matched"] else "✗ miss"
        lines.append(
            f"  #{m['rank']:>2} [{m['start']:.1f}s - {m['end']:.1f}s]  {status}"
        )
    lines.append("")

    # LLM re-rank comparison
    if llm_eval:
        lines.append("-" * 40)
        lines.append("LLM Re-rank comparison:")
        lines.append(f"  Signal-only  Precision@{k}: {eval_result[f'precision@{k}']:.2%}")
        lines.append(f"  With Groq    Precision@{k}: {llm_eval[f'precision@{k}']:.2%}")
        delta = llm_eval[f"precision@{k}"] - eval_result[f"precision@{k}"]
        lines.append(f"  Delta:       {delta:+.2%}")
        lines.append("")

    # Ablation
    if ablation_results:
        lines.append("-" * 40)
        lines.append("Per-signal ablation:")
        lines.append(f"  {'Config':<25} {'P@' + str(k):>8} {'Recall':>8}")
        lines.append(f"  {'-' * 25} {'-' * 8} {'-' * 8}")
        for r in ablation_results:
            lines.append(
                f"  {r['config']:<25} {r[f'precision@{k}']:>8.2%} {r['recall']:>8.2%}"
            )
    lines.append("")
    lines.append("=" * 60)
    return "\n".join(lines)
