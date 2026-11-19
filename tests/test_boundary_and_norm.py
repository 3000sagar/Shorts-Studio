"""
Unit tests for boundary snapping and score normalisation.
Uses synthetic data only — no video files needed.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pytest

from shorts.boundary import (
    snap_start,
    snap_end,
    snap_to_word_boundary,
    find_silence_gaps,
    check_hook,
)
from shorts.utils import robust_zscore, percentile_norm, smooth, STEP
from shorts.config import get_signal_weights
from shorts.picker import combine_signals, pick_peaks


# ===========================================================================
# Boundary snapping tests
# ===========================================================================

def _make_words(specs: list[tuple[float, float, str]]) -> list[dict]:
    """Helper: create word dicts from (start, end, word) tuples."""
    return [{"word": w, "start": s, "end": e, "probability": 0.9} for s, e, w in specs]


class TestSnapStart:
    def test_snaps_to_word_start(self):
        """Start should snap to the beginning of a word, not mid-word."""
        words = _make_words([
            (10.0, 10.5, "hello"),
            (10.6, 11.0, "world"),
            (11.5, 12.0, "test"),
        ])
        # Target 10.3 is mid-word "hello" — should snap to 10.0
        result = snap_start(10.3, words, [], max_shift=3.0)
        assert result == 10.0

    def test_snaps_forward_to_next_word(self):
        """If target is in a gap before a word, snap to that word's start."""
        words = _make_words([
            (5.0, 5.5, "earlier"),
            (10.0, 10.5, "hello"),
        ])
        result = snap_start(9.8, words, [], max_shift=3.0)
        # Should pick 10.0 (closest word start)
        assert result == 10.0

    def test_no_shift_beyond_max(self):
        """Should not shift more than max_shift seconds."""
        words = _make_words([
            (20.0, 20.5, "far"),
        ])
        result = snap_start(10.0, words, [], max_shift=3.0)
        # 20.0 is 10 seconds away, beyond max_shift
        assert result == 10.0  # unchanged

    def test_empty_words(self):
        """With no words, return target unchanged."""
        result = snap_start(10.0, [], [], max_shift=3.0)
        assert result == 10.0


class TestSnapEnd:
    def test_snaps_to_word_end(self):
        """End should snap to the end of a word, not mid-word."""
        words = _make_words([
            (10.0, 10.5, "hello"),
            (10.6, 11.2, "world"),
            (11.5, 12.0, "test"),
        ])
        # Target 11.0 is mid-word "world" — should snap to end (11.2 + pad)
        result = snap_end(11.0, words, [], max_shift=3.0)
        assert abs(result - 11.5) < 0.5  # 11.2 + 0.3 pad

    def test_snaps_after_last_word(self):
        words = _make_words([
            (10.0, 10.5, "hello"),
        ])
        result = snap_end(10.3, words, [], max_shift=3.0)
        # Should snap to 10.5 + 0.3 pad = 10.8
        assert abs(result - 10.8) < 0.1

    def test_empty_words(self):
        result = snap_end(10.0, [], [], max_shift=3.0)
        assert result == 10.0


class TestSilenceGaps:
    def test_finds_gaps(self):
        """Should find silence regions in an RMS signal."""
        rms = np.array([0.5, 0.4, 0.001, 0.001, 0.001, 0.4, 0.5], dtype=np.float32)
        gaps = find_silence_gaps(rms, threshold=0.02, min_gap=0.1)
        assert len(gaps) >= 1
        # Gap should be around bins 2-4 (1.0s to 2.5s)
        assert gaps[0][0] <= 2.5 * STEP
        assert gaps[0][1] >= 2.0 * STEP

    def test_no_silence(self):
        rms = np.ones(100, dtype=np.float32) * 0.5
        gaps = find_silence_gaps(rms, threshold=0.02)
        assert len(gaps) == 0


class TestCheckHook:
    def test_has_speech_hook(self):
        """Clip with speech in first 2 seconds should pass hook check."""
        words = _make_words([
            (10.0, 10.5, "look"),
            (10.6, 11.0, "out"),
        ])
        assert check_hook(10.0, words, None, hook_window=2.0) is True

    def test_no_speech_no_audio(self):
        """No speech and no audio → no hook."""
        words = _make_words([
            (15.0, 15.5, "later"),
        ])
        assert check_hook(10.0, words, None, hook_window=2.0) is False

    def test_loud_audio_no_speech(self):
        """Loud audio even without speech should count as hook."""
        rms = np.ones(100, dtype=np.float32) * 0.5
        assert check_hook(0.0, [], rms, hook_window=2.0, dead_air_thresh=0.02) is True


# ===========================================================================
# Score normalisation tests
# ===========================================================================

class TestRobustZscore:
    def test_basic(self):
        x = np.array([1, 2, 3, 4, 100], dtype=np.float64)
        z = robust_zscore(x)
        # Median = 3, MAD = 1, so z[0] should be (1-3)/(1*1.4826) ≈ -1.35
        assert z[0] < 0
        assert z[-1] > 5  # Outlier should have large z-score

    def test_constant(self):
        x = np.ones(10)
        z = robust_zscore(x)
        # All same → z should be 0 (MAD=0, fallback scale=1)
        assert np.allclose(z, 0)

    def test_symmetry(self):
        x = np.array([-2, -1, 0, 1, 2], dtype=np.float64)
        z = robust_zscore(x)
        assert abs(z[2]) < 0.01  # Median is 0


class TestPercentileNorm:
    def test_range(self):
        x = np.random.randn(1000)
        normed = percentile_norm(x)
        assert normed.min() >= 0.0
        assert normed.max() <= 1.0

    def test_constant(self):
        x = np.ones(100)
        normed = percentile_norm(x)
        assert np.allclose(normed, 0.0)

    def test_outliers_clipped(self):
        x = np.array([0, 0, 0, 0, 1, 1, 1, 1, 100], dtype=np.float64)
        normed = percentile_norm(x)
        # 100 should be clipped to 1.0
        assert normed[-1] == 1.0


class TestSmooth:
    def test_preserves_length(self):
        x = np.random.randn(100)
        s = smooth(x, 2.0)
        assert len(s) == len(x)

    def test_reduces_noise(self):
        x = np.random.randn(1000)
        s = smooth(x, 5.0)
        assert s.std() < x.std()


# ===========================================================================
# Signal weight renormalisation tests
# ===========================================================================

class TestSignalWeights:
    def test_all_present(self):
        cfg = {
            "signals": {
                "audio": {"weight": 0.3, "enabled": True},
                "visual": {"weight": 0.3, "enabled": True},
                "transcript": {"weight": 0.4, "enabled": True},
            }
        }
        w = get_signal_weights(cfg, {"audio", "visual", "transcript"})
        assert abs(sum(w.values()) - 1.0) < 1e-6

    def test_missing_signal_renormalises(self):
        cfg = {
            "signals": {
                "audio": {"weight": 0.3, "enabled": True},
                "visual": {"weight": 0.3, "enabled": True},
                "transcript": {"weight": 0.4, "enabled": True},
            }
        }
        # Transcript is missing
        w = get_signal_weights(cfg, {"audio", "visual"})
        assert "transcript" not in w
        assert abs(sum(w.values()) - 1.0) < 1e-6
        # Audio and visual should each be 0.5
        assert abs(w["audio"] - 0.5) < 1e-6

    def test_disabled_signal(self):
        cfg = {
            "signals": {
                "audio": {"weight": 0.5, "enabled": True},
                "visual": {"weight": 0.5, "enabled": False},
            }
        }
        w = get_signal_weights(cfg, {"audio", "visual"})
        assert "visual" not in w
        assert abs(w["audio"] - 1.0) < 1e-6

    def test_no_signals_fallback(self):
        cfg = {"signals": {}}
        w = get_signal_weights(cfg, {"audio"})
        assert abs(w["audio"] - 1.0) < 1e-6


# ===========================================================================
# Combine signals + peak picking on synthetic data
# ===========================================================================

class TestCombineSignals:
    def test_weighted_sum(self):
        sig_a = np.array([0.0, 0.5, 1.0, 0.5, 0.0], dtype=np.float32)
        sig_b = np.array([0.0, 0.0, 0.5, 1.0, 0.5], dtype=np.float32)
        combined = combine_signals(
            {"a": sig_a, "b": sig_b},
            {"a": 0.6, "b": 0.4},
            duration=2.5,
        )
        assert len(combined) == 5
        # At bin 2: 0.6*1.0 + 0.4*0.5 = 0.8
        assert abs(combined[2] - 0.8) < 0.01

    def test_mismatched_lengths(self):
        sig_a = np.ones(10, dtype=np.float32)
        sig_b = np.ones(8, dtype=np.float32)
        combined = combine_signals(
            {"a": sig_a, "b": sig_b},
            {"a": 0.5, "b": 0.5},
            duration=5.0,
        )
        assert len(combined) == 8  # Trimmed to shortest


class TestPickPeaks:
    def test_finds_peak(self):
        # Create a signal with a clear peak at bin 50
        score = np.zeros(200, dtype=np.float32)
        score[50] = 1.0
        cfg = {
            "picking": {"edge_ignore": 5, "min_score": 0.1, "top_n": 5},
            "cutting": {"min_separation": 20},
        }
        peaks = pick_peaks(score, 100.0, cfg)
        assert len(peaks) >= 1
        assert peaks[0]["peak_bin"] == 50

    def test_separation(self):
        # Two peaks at bins 50 and 55 (2.5 seconds apart)
        score = np.zeros(200, dtype=np.float32)
        score[50] = 1.0
        score[55] = 0.9
        cfg = {
            "picking": {"edge_ignore": 5, "min_score": 0.1, "top_n": 5},
            "cutting": {"min_separation": 10},  # 10s min separation
        }
        peaks = pick_peaks(score, 100.0, cfg)
        # With 10s separation and 0.5s bins = 20 bins separation
        # Peaks are only 5 bins apart, so only 1 should be picked
        assert len(peaks) == 1

    def test_no_peaks_below_threshold(self):
        score = np.ones(200, dtype=np.float32) * 0.1
        cfg = {
            "picking": {"edge_ignore": 5, "min_score": 0.5, "top_n": 5},
            "cutting": {"min_separation": 20},
        }
        peaks = pick_peaks(score, 100.0, cfg)
        assert len(peaks) == 0

    def test_edge_ignore(self):
        score = np.zeros(200, dtype=np.float32)
        score[5] = 1.0  # Within edge ignore zone (5 seconds = 10 bins)
        cfg = {
            "picking": {"edge_ignore": 10, "min_score": 0.1, "top_n": 5},
            "cutting": {"min_separation": 20},
        }
        peaks = pick_peaks(score, 100.0, cfg)
        # Peak at bin 5 should be ignored (within first 20 bins = 10s)
        for p in peaks:
            assert p["peak_bin"] != 5


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
