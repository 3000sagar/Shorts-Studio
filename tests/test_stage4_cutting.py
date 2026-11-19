"""
Unit tests for Stage 4: Peak picking, separation, word/silence snapping,
15-59s limits, 20-45s target, hook check on the first 2s, and candidates structure.
"""
import numpy as np
import pytest

from shorts.picker import pick_peaks, build_candidates
from shorts.boundary import check_hook, snap_start, snap_end, find_silence_gaps
from shorts.utils import STEP


class TestCuttingLimitsAndTarget:
    def test_peak_picking_separation(self):
        cfg = {
            "picking": {"edge_ignore": 10, "min_score": 0.3, "top_n": 5},
            "cutting": {"min_separation": 30},
        }
        score = np.zeros(200, dtype=np.float32)
        score[50] = 0.9   # t = 25s
        score[55] = 0.85  # t = 27.5s (within 30s separation of t=25s, must be suppressed)
        score[120] = 0.8  # t = 60s (outside separation)

        peaks = pick_peaks(score, duration=100.0, cfg=cfg)
        assert len(peaks) == 2
        peak_times = [p["peak_time"] for p in peaks]
        assert 25.0 in peak_times
        assert 60.0 in peak_times
        assert 27.5 not in peak_times

    def test_duration_limits_enforced(self):
        cfg = {
            "cutting": {
                "min_duration": 15,
                "max_duration": 59,
                "target_min": 20,
                "target_max": 45,
                "setup_before_peak": [5, 12],
                "tail_after_payoff": [1, 2],
                "min_separation": 45,
                "hook_window": 2.0,
                "dead_air_threshold": 0.02,
            },
            "picking": {"top_n": 5},
        }
        # Peak at 50s
        peaks = [{"peak_bin": 100, "peak_time": 50.0, "peak_score": 0.9}]
        score = np.ones(300, dtype=np.float32) * 0.5
        score[100] = 0.9
        signals = {"audio": score}

        candidates = build_candidates(
            peaks=peaks,
            score=score,
            signals=signals,
            words=[],
            audio_rms=np.ones(300, dtype=np.float32) * 0.1,
            duration=150.0,
            cfg=cfg,
        )
        assert len(candidates) == 1
        c = candidates[0]
        # Check hard limits: 15 <= length <= 59
        assert 15.0 <= c["length"] <= 59.0
        # Check required fields
        assert "rank" in c
        assert "start" in c
        assert "end" in c
        assert "length" in c
        assert "timestamp" in c
        assert "total_score" in c
        assert "signal_scores" in c
        assert "has_hook" in c
        assert "transcript_snippet" in c
        assert "reason" in c

    def test_hook_check_first_2s(self):
        # Clip starts at 10.0s. Words in [10.0, 11.5] should trigger hook.
        words = [{"word": "Look", "start": 10.5, "end": 11.0, "probability": 0.9}]
        assert check_hook(10.0, words, audio_rms=None, hook_window=2.0) is True

        # Words starting at 13.0s (after 2s hook window) should NOT trigger hook.
        words_late = [{"word": "Late", "start": 13.0, "end": 13.5, "probability": 0.9}]
        assert check_hook(10.0, words_late, audio_rms=None, hook_window=2.0) is False

    def test_snap_to_silence_gaps_when_no_words(self):
        # Silence gap at 8.0s - 10.0s, speech resumes at 10.0s
        silence_gaps = [(8.0, 10.0)]
        target_start = 9.5
        snapped = snap_start(target_start, words=[], silence_gaps=silence_gaps, max_shift=2.0)
        # Should snap to end of silence (10.0s)
        assert abs(snapped - 10.0) < 0.1
