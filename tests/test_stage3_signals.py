"""
Unit tests for Stage 3: Signal extraction, speech/hype scoring, audio features, and weight re-normalisation.
"""
import numpy as np
import pytest

from shorts.config import get_signal_weights
from shorts.signals.heatmap import extract_heatmap_signal
from shorts.signals.chat import extract_chat_signal
from shorts.signals.audio import _loudness_jump, _silence_then_burst
from shorts.signals.transcript import extract_transcript_signal, _build_hype_pattern
from shorts.utils import STEP


class TestSignalRenormalisation:
    def test_missing_signals_renormalise(self):
        cfg = {
            "signals": {
                "heatmap": {"weight": 0.25, "enabled": True},
                "chat_rate": {"weight": 0.20, "enabled": True},
                "audio": {"weight": 0.25, "enabled": True},
                "transcript": {"weight": 0.15, "enabled": True},
                "visual": {"weight": 0.15, "enabled": True},
            }
        }
        # Only audio and visual present
        w = get_signal_weights(cfg, {"audio", "visual"})
        assert pytest.approx(sum(w.values()), 1e-6) == 1.0
        assert w["audio"] == pytest.approx(0.25 / 0.40, 1e-3)
        assert w["visual"] == pytest.approx(0.15 / 0.40, 1e-3)

        # Single signal present
        w_single = get_signal_weights(cfg, {"audio"})
        assert w_single == {"audio": 1.0}

        # Empty signals fallback
        w_empty = get_signal_weights(cfg, set())
        assert w_empty == {}


class TestHeatmapSignal:
    def test_extract_heatmap_signal(self):
        heatmap_data = [
            {"start_time": 10.0, "end_time": 20.0, "value": 0.8},
            {"start_time": 30.0, "end_time": 40.0, "value": 0.3},
        ]
        sig = extract_heatmap_signal(heatmap_data, duration=60.0)
        assert sig is not None
        assert len(sig) == int(60.0 / STEP) + 1
        # Peak should be around 10-20s
        bin_15s = int(15.0 / STEP)
        assert sig[bin_15s] > 0.5

    def test_empty_heatmap(self):
        assert extract_heatmap_signal(None, 60.0) is None
        assert extract_heatmap_signal([], 60.0) is None


class TestAudioSignals:
    def test_loudness_jump(self):
        # Baseline ~0.1, jump to 1.0 at index 50
        rms = np.ones(100, dtype=np.float32) * 0.1
        rms[50:55] = 1.0
        jump = _loudness_jump(rms, baseline_window=5.0)
        assert jump[50] > 0.5
        assert jump[10] < 0.2

    def test_silence_then_burst(self):
        # Silent for 10 bins, then sudden loud burst at bin 15
        rms = np.zeros(30, dtype=np.float32)
        rms[0:15] = 0.001
        rms[15] = 0.8
        rms[16:30] = 0.4
        stb = _silence_then_burst(rms, silence_gap=1.5)
        # Should peak at bin 15
        assert stb[15] == pytest.approx(0.8, 1e-3)
        assert stb[0] == 0.0


class TestTranscriptSignals:
    def test_hype_words_and_exclamations(self):
        cfg = {
            "signals": {
                "transcript": {
                    "hype_words": ["insane", "clutch", "holy", "let's go"],
                    "exclamation_boost": 1.5,
                    "speech_rate_window": 5.0,
                }
            }
        }
        words = [
            {"word": "that", "start": 10.0, "end": 10.3, "probability": 0.9},
            {"word": "was", "start": 10.4, "end": 10.6, "probability": 0.9},
            {"word": "INSANE!", "start": 10.7, "end": 11.2, "probability": 0.95},
            {"word": "clutch!", "start": 11.3, "end": 11.8, "probability": 0.95},
        ]
        sig = extract_transcript_signal(words, duration=30.0, cfg=cfg)
        assert sig is not None
        # Peak around 10-12s
        bin_peak = int(11.0 / STEP)
        assert sig[bin_peak] > 0.5
        # Far away from peak should be lower
        bin_quiet = int(25.0 / STEP)
        assert sig[bin_quiet] < sig[bin_peak]

    def test_laughter_detection(self):
        cfg = {
            "signals": {
                "transcript": {
                    "hype_words": [],
                    "exclamation_boost": 1.0,
                    "speech_rate_window": 5.0,
                }
            }
        }
        words = [
            {"word": "haha", "start": 5.0, "end": 5.5, "probability": 0.9},
            {"word": "lol", "start": 5.6, "end": 6.0, "probability": 0.9},
        ]
        sig = extract_transcript_signal(words, duration=20.0, cfg=cfg)
        assert sig is not None
        assert sig[int(5.5 / STEP)] > 0.3
