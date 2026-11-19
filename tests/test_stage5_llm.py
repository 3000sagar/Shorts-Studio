"""
Unit tests for Stage 5: Groq re-rank schema validation, retry, and fallback.
"""
import pytest

from shorts.signals.llm_rerank import _validate_response, rerank_candidates


def test_validate_response_valid():
    candidates = [{"id": 0}, {"id": 1}]
    parsed = {
        "candidates": [
            {"id": 0, "score": 8.5, "hook_line": "Watch this!", "reason": "High energy"},
            {"id": 1, "score": 6.0, "hook_line": "Wait for it", "reason": "Good climax"},
        ]
    }
    validated = _validate_response(parsed, candidates)
    assert validated is not None
    assert len(validated) == 2
    assert validated[0]["score"] == 8.5
    assert validated[1]["id"] == 1


def test_validate_response_invalid_structure():
    candidates = [{"id": 0}]
    assert _validate_response("not a dict", candidates) is None
    assert _validate_response({}, candidates) is None
    assert _validate_response({"candidates": "not a list"}, candidates) is None


def test_rerank_fallback_when_no_api_key():
    candidates = [
        {"start": 10.0, "end": 35.0, "total_score": 0.8},
        {"start": 40.0, "end": 65.0, "total_score": 0.6},
    ]
    cfg = {"llm_rerank": {"enabled": True, "top_k": 25, "max_retries": 1}}
    # When api_key is None or empty:
    res = rerank_candidates(candidates, api_key=None, model="llama3-8b-8192", cfg=cfg)
    assert len(res) == 2
    assert all(c["rerank_path"] == "signal_only" for c in res)
    # No crash, order preserved
    assert res[0]["total_score"] == 0.8


def test_rerank_fallback_when_api_fails():
    candidates = [
        {"id": 0, "start": 10.0, "end": 35.0, "total_score": 0.8},
    ]
    cfg = {"llm_rerank": {"enabled": True, "top_k": 25, "max_retries": 1}}
    # Fake invalid key
    res = rerank_candidates(candidates, api_key="invalid_key_123", model="invalid_model", cfg=cfg)
    assert len(res) == 1
    assert "signal_only" in res[0]["rerank_path"]
