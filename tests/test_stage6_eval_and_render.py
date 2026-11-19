"""
Unit tests for Stage 6: Evaluation (precision@10, recall, ablation) and render integration.
"""
import tempfile
from pathlib import Path
import pytest

from shorts.evaluate import load_labels, precision_at_k, recall, evaluate, compare_llm_ablation, format_eval_report
from shorts.render import find_gameclip, render_clip
from shorts.utils import robust_zscore, percentile_norm


class TestEvalMetrics:
    def test_load_labels(self):
        with tempfile.NamedTemporaryFile("w+", delete=False, suffix=".csv") as tmp:
            tmp.write("video,start,end\n")
            tmp.write("gameplay.mp4,10.0,30.0\n")
            tmp.write("gameplay.mp4,50.5,75.0\n")
            tmp_path = Path(tmp.name)

        try:
            labels = load_labels(tmp_path)
            assert len(labels) == 2
            assert labels[0]["video"] == "gameplay.mp4"
            assert labels[0]["start"] == 10.0
            assert labels[0]["end"] == 30.0
        finally:
            tmp_path.unlink()

    def test_precision_and_recall(self):
        labels = [
            {"video": "test.mp4", "start": 10.0, "end": 30.0},
            {"video": "test.mp4", "start": 60.0, "end": 90.0},
        ]
        candidates = [
            {"rank": 1, "start": 12.0, "end": 32.0},  # Overlaps label 1 (IoU > 0.3) -> Match
            {"rank": 2, "start": 120.0, "end": 145.0}, # No match
        ]
        p_at_2 = precision_at_k(candidates, labels, k=2)
        rec = recall(candidates, labels)
        assert p_at_2 == 0.5  # 1 out of 2 matched
        assert rec == 0.5     # 1 out of 2 labels covered

    def test_compare_llm_ablation(self):
        labels = [{"video": "test.mp4", "start": 10.0, "end": 30.0}]
        candidates = [
            {
                "rank": 1,
                "start": 10.0,
                "end": 30.0,
                "total_score": 0.9,
                "signal_scores": {"audio": 0.5, "visual": 0.4},
                "rerank_path": "groq_llm",
            },
            {
                "rank": 2,
                "start": 50.0,
                "end": 70.0,
                "total_score": 0.7,
                "signal_scores": {"audio": 0.8, "visual": 0.8},
                "rerank_path": "groq_llm",
            },
        ]
        sig_eval, llm_eval = compare_llm_ablation(candidates, labels, "test.mp4", k=2)
        assert sig_eval["n_labels"] == 1
        assert llm_eval["n_labels"] == 1
        report = format_eval_report(sig_eval, llm_eval=llm_eval)
        assert "EVALUATION REPORT" in report
        assert "LLM Re-rank comparison" in report


class TestRenderSubprocess:
    def test_find_gameclip_finds_project_root_file(self):
        gc = find_gameclip()
        assert gc is not None
        assert gc.name == "gameclip.py"
        assert gc.exists()
