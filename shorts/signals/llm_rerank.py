"""
Signal 6 (optional): Groq LLM re-ranking of top candidates.

Sends transcript + signal scores for top ~25 candidates in ONE request.
Uses response_format json_schema when supported, otherwise json_object.
Falls back to signal-only ranking on any failure.
"""
from __future__ import annotations

import json
import logging
import time
from typing import Any

logger = logging.getLogger("shorts")

# JSON schema for structured output
_RERANK_SCHEMA = {
    "type": "object",
    "properties": {
        "candidates": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "score": {"type": "number", "minimum": 0, "maximum": 10},
                    "hook_line": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["id", "score", "hook_line", "reason"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["candidates"],
    "additionalProperties": False,
}


def _build_prompt(candidates: list[dict], category: str = "gaming") -> str:
    """Build the prompt text with candidate data."""
    lines = [
        f"You are an expert {category} short-form editor. Below are candidate moments "
        "from a source video, each with signal scores and a transcript snippet.",
        "",
        "Rate each candidate 0-10 for how likely it would make a compelling, "
        "viral short-form clip. Consider:",
        "- Does it have a clear hook in the first 2 seconds?",
        "- Is there a clear payoff appropriate to this category (joke, reaction, reveal, result, or unexpected event)?",
        "- Can a viewer understand the moment without knowing the full source?",
        "- Use opening visual motion as supporting evidence only; do not treat motion alone as proof of an interesting hook.",
        "- Avoid repetitive/generic moments.",
        "",
        "Candidates:",
    ]
    for c in candidates:
        lines.append(
            f"\n--- Candidate {c['id']} ---\n"
            f"Time: {c.get('timestamp', '?')}\n"
            f"Duration: {c.get('length', '?')}s\n"
            f"Opening hook evidence: {c.get('hook_evidence', 'unknown')}\n"
            f"Opening visual activity score: {c.get('opening_visual_score', 'unknown')}\n"
            f"Signal scores: {json.dumps(c.get('signal_scores', {}))}\n"
            f"Transcript: {c.get('transcript_snippet', '(no speech)')}\n"
        )
    lines.append(
        "\nReturn a JSON object with a 'candidates' array. For each candidate, "
        "provide: id (integer), score (0-10 number), hook_line (the best opening "
        "line or description for the hook), reason (why this score)."
    )
    return "\n".join(lines)


def _try_rerank(
    api_key: str,
    model: str,
    candidates: list[dict],
    max_retries: int,
    category: str = "gaming",
) -> list[dict] | None:
    """
    Attempt LLM re-ranking via Groq SDK or plain requests.
    Returns list of {id, score, hook_line, reason} or None on failure.
    """
    prompt = _build_prompt(candidates, category)

    # Try Groq SDK first
    try:
        from groq import Groq
        client = Groq(api_key=api_key)
    except ImportError:
        # Fall back to requests
        return _try_rerank_requests(api_key, model, prompt, candidates, max_retries)
    except Exception as e:
        logger.warning(f"Groq SDK init failed: {e}")
        return _try_rerank_requests(api_key, model, prompt, candidates, max_retries)

    for attempt in range(max_retries + 1):
        try:
            # Try json_schema first (strict mode)
            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    response_format={
                        "type": "json_schema",
                        "json_schema": {
                            "name": "rerank_response",
                            "strict": True,
                            "schema": _RERANK_SCHEMA,
                        },
                    },
                    temperature=0.3,
                    max_tokens=4096,
                )
            except Exception:
                # Fallback to json_object mode
                response = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    response_format={"type": "json_object"},
                    temperature=0.3,
                    max_tokens=4096,
                )

            content = response.choices[0].message.content
            parsed = json.loads(content)
            results = _validate_response(parsed, candidates)
            if results:
                return results

            if attempt < max_retries:
                logger.warning("Invalid LLM response format, retrying...")
                continue
            return None

        except Exception as e:
            err_str = str(e)
            if "429" in err_str:
                # Rate limited — check for retry-after
                wait = 5
                try:
                    if hasattr(e, "response") and e.response is not None:
                        ra = e.response.headers.get("retry-after")
                        if ra:
                            wait = int(ra) + 1
                except Exception:
                    pass
                if attempt < max_retries:
                    logger.warning(f"Rate limited, waiting {wait}s before retry...")
                    time.sleep(wait)
                    continue
            logger.warning(f"Groq API error (attempt {attempt + 1}): {e}")
            if attempt >= max_retries:
                return None

    return None


def _try_rerank_requests(
    api_key: str,
    model: str,
    prompt: str,
    candidates: list[dict],
    max_retries: int,
) -> list[dict] | None:
    """Fallback: use plain requests to Groq API."""
    try:
        import requests
    except ImportError:
        try:
            import urllib.request
            import urllib.error
            return _try_rerank_urllib(api_key, model, prompt, candidates, max_retries)
        except Exception:
            logger.warning("Neither requests nor urllib available for Groq API")
            return None

    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    for attempt in range(max_retries + 1):
        try:
            body: dict[str, Any] = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "response_format": {"type": "json_object"},
                "temperature": 0.3,
                "max_tokens": 4096,
            }
            resp = requests.post(url, headers=headers, json=body, timeout=60)

            if resp.status_code == 429:
                wait = int(resp.headers.get("retry-after", 5)) + 1
                if attempt < max_retries:
                    logger.warning(f"Rate limited, waiting {wait}s...")
                    time.sleep(wait)
                    continue
                return None

            if resp.status_code == 400:
                logger.warning(f"Groq API 400: {resp.text}")
                return None

            resp.raise_for_status()
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
            parsed = json.loads(content)
            results = _validate_response(parsed, candidates)
            if results:
                return results

            if attempt < max_retries:
                logger.warning("Invalid LLM response, retrying...")
                continue
            return None

        except Exception as e:
            logger.warning(f"Groq request error (attempt {attempt + 1}): {e}")
            if attempt >= max_retries:
                return None

    return None


def _try_rerank_urllib(
    api_key: str,
    model: str,
    prompt: str,
    candidates: list[dict],
    max_retries: int,
) -> list[dict] | None:
    """Last-resort fallback using urllib."""
    import urllib.request
    import urllib.error

    url = "https://api.groq.com/openai/v1/chat/completions"

    for attempt in range(max_retries + 1):
        try:
            body = json.dumps({
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "response_format": {"type": "json_object"},
                "temperature": 0.3,
                "max_tokens": 4096,
            }).encode()
            req = urllib.request.Request(
                url,
                data=body,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode())
            content = data["choices"][0]["message"]["content"]
            parsed = json.loads(content)
            results = _validate_response(parsed, candidates)
            if results:
                return results
            if attempt < max_retries:
                continue
            return None
        except urllib.error.HTTPError as e:
            if e.code == 429:
                wait = int(e.headers.get("retry-after", 5)) + 1
                if attempt < max_retries:
                    time.sleep(wait)
                    continue
            logger.warning(f"Groq urllib error: {e}")
            return None
        except Exception as e:
            logger.warning(f"Groq urllib error: {e}")
            if attempt >= max_retries:
                return None
    return None


def _validate_response(parsed: dict, candidates: list[dict]) -> list[dict] | None:
    """Validate the LLM response has the expected structure."""
    if not isinstance(parsed, dict):
        return None

    items = parsed.get("candidates")
    if not isinstance(items, list):
        return None

    valid_ids = {c["id"] for c in candidates}
    results = []
    for item in items:
        if not isinstance(item, dict):
            continue
        cid = item.get("id")
        score = item.get("score")
        hook = item.get("hook_line", "")
        reason = item.get("reason", "")
        if cid is None or score is None:
            continue
        if cid not in valid_ids:
            continue
        try:
            score = float(score)
            score = max(0, min(10, score))
        except (TypeError, ValueError):
            continue
        results.append({
            "id": int(cid),
            "score": score,
            "hook_line": str(hook),
            "reason": str(reason),
        })

    if len(results) < len(candidates) * 0.5:
        # Too many missing — treat as failure
        return None

    return results


def rerank_candidates(
    candidates: list[dict],
    api_key: str | None,
    model: str | None,
    cfg: dict,
    category: str = "gaming",
) -> list[dict]:
    """
    Re-rank candidates using Groq LLM. Returns candidates with updated
    scores and rankings. Falls back to signal-only ranking on failure.
    """
    llm_cfg = cfg.get("llm_rerank", {})
    enabled = llm_cfg.get("enabled", True)
    top_k = int(llm_cfg.get("top_k", 25))
    max_retries = int(llm_cfg.get("max_retries", 1))

    if not enabled or not api_key or not model:
        if not api_key:
            logger.info("GROQ_API_KEY not set — using signal-only ranking")
        else:
            logger.info("LLM re-ranking disabled in config")
        for c in candidates:
            c["rerank_path"] = "signal_only"
        return candidates

    logger.info(f"LLM re-ranking top {min(top_k, len(candidates))} candidates via Groq ({model})...")

    # Prepare subset for LLM
    to_rank = candidates[:top_k]
    for i, c in enumerate(to_rank):
        c["id"] = i

    results = _try_rerank(api_key, model, to_rank, max_retries, category)

    if results is None:
        logger.warning("LLM re-ranking failed — falling back to signal-only ranking")
        for c in candidates:
            c["rerank_path"] = "signal_only_llm_failed"
        return candidates

    logger.info(f"LLM re-ranking succeeded: {len(results)} candidates scored")

    # Apply LLM scores
    llm_map = {r["id"]: r for r in results}
    for c in candidates:
        cid = c.get("id")
        if cid is not None and cid in llm_map:
            lr = llm_map[cid]
            # Blend signal score with LLM score (LLM score normalised to 0-1)
            llm_norm = lr["score"] / 10.0
            c["llm_score"] = lr["score"]
            c["hook_line"] = lr["hook_line"]
            c["llm_reason"] = lr["reason"]
            # Final score: 60% signal, 40% LLM
            c["total_score"] = 0.6 * c.get("total_score", 0) + 0.4 * llm_norm
            c["rerank_path"] = "groq_llm"
        else:
            c["rerank_path"] = "signal_only_not_ranked"

    # Re-sort by final score
    candidates.sort(key=lambda c: c.get("total_score", 0), reverse=True)
    for rank, c in enumerate(candidates, 1):
        c["rank"] = rank

    return candidates
