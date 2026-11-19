"""
Unit tests for Stage 2: Package skeleton, config, caching, and moments.py logic.
"""
import tempfile
from pathlib import Path
import numpy as np
import pytest

from shorts.config import load_config, get_signal_weights
from shorts.utils import cache_dir, file_hash, save_cache, load_cached, save_cache_npy, load_cached_npy
from shorts.signals.visual import HUD_BOX, HUD_BLUE_FRAC, HUD_FLOOR, _extract_motion_and_hud


def test_load_config_defaults():
    cfg = load_config()
    assert "signals" in cfg
    assert "visual" in cfg["signals"]
    # HUD check must be off by default
    assert cfg["signals"]["visual"].get("hud_check", False) is False
    assert "cutting" in cfg
    assert cfg["cutting"]["min_duration"] == 15
    assert cfg["cutting"]["max_duration"] == 59


def test_signal_weight_renormalisation():
    cfg = {
        "signals": {
            "heatmap": {"weight": 0.25, "enabled": True},
            "chat_rate": {"weight": 0.20, "enabled": True},
            "audio": {"weight": 0.25, "enabled": True},
            "transcript": {"weight": 0.15, "enabled": True},
            "visual": {"weight": 0.15, "enabled": True},
        }
    }
    # When all are available:
    all_sigs = {"heatmap", "chat_rate", "audio", "transcript", "visual"}
    w_all = get_signal_weights(cfg, all_sigs)
    assert pytest.approx(sum(w_all.values()), 1e-5) == 1.0

    # When only audio and visual are available (e.g. offline video without transcript or chat):
    partial = {"audio", "visual"}
    w_partial = get_signal_weights(cfg, partial)
    assert set(w_partial.keys()) == partial
    assert pytest.approx(sum(w_partial.values()), 1e-5) == 1.0
    # 0.25 / (0.25 + 0.15) = 0.625
    assert pytest.approx(w_partial["audio"], 1e-3) == 0.625
    assert pytest.approx(w_partial["visual"], 1e-3) == 0.375


def test_caching_roundtrip():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        cdir = cache_dir(root)
        assert cdir.exists()

        # Test JSON caching
        json_file = cdir / "test.json"
        data = {"hello": "world", "num": 42}
        save_cache(json_file, data)
        loaded = load_cached(json_file)
        assert loaded == data

        # Test npy caching
        npy_file = cdir / "test.npy"
        arr = np.array([1.0, 2.5, 3.7], dtype=np.float32)
        save_cache_npy(npy_file, arr)
        loaded_arr = load_cached_npy(npy_file)
        np.testing.assert_allclose(arr, loaded_arr)


def test_hud_defaults_match_moments():
    # Verify Spider-Man 2 HUD parameters match moments.py exactly
    assert HUD_BOX == (0.83, 0.98, 0.80, 0.96)
    assert HUD_BLUE_FRAC == 0.12
    assert HUD_FLOOR == 0.2
