"""
Configuration loader: reads config.yaml and .env, provides defaults.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_CONFIG = _ROOT / "config.yaml"


def load_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load config.yaml, overlay with env vars, return dict."""
    path = config_path or _DEFAULT_CONFIG
    if path.exists():
        with open(path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    else:
        cfg = {}
    return cfg


def load_env() -> dict[str, str | None]:
    """Load .env and return the four expected keys."""
    env_file = _ROOT / ".env"
    if env_file.exists():
        load_dotenv(env_file, override=False)
    return {
        "GROQ_API_KEY": os.environ.get("GROQ_API_KEY"),
        "GROQ_MODEL": os.environ.get("GROQ_MODEL"),
        "WHISPER_MODEL": os.environ.get("WHISPER_MODEL", "small"),
        "WHISPER_DEVICE": os.environ.get("WHISPER_DEVICE", "auto"),
    }


def get_signal_weights(cfg: dict, available_signals: set[str]) -> dict[str, float]:
    """
    Return normalised weights for the signals that are actually available.
    Missing signals get weight 0 and the rest are renormalised to sum to 1.
    """
    sig_cfg = cfg.get("signals", {})
    raw: dict[str, float] = {}
    for name, scfg in sig_cfg.items():
        if not scfg.get("enabled", True):
            continue
        if name in available_signals:
            raw[name] = float(scfg.get("weight", 0.0))
    total = sum(raw.values())
    if total < 1e-9:
        # Fallback: equal weights for whatever is available
        n = len(available_signals) or 1
        return {s: 1.0 / n for s in available_signals}
    return {k: v / total for k, v in raw.items()}
