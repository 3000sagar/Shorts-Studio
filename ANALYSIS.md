# Project Analysis: Gameplay Short Generator

## Existing Files

### 1. `moments.py` (247 lines) — The only code file
**What it does:** Finds high-energy moments in a local gameplay video using two signals:
- **Audio loudness** (RMS per 0.5s bin via ffmpeg → raw PCM → numpy)
- **Frame motion** (mean absolute diff of downscaled grayscale frames at 2fps)
- **HUD detection** (checks for blue minimap pixels in a hardcoded box → demotes cutscenes)

Combines signals as `0.55 * loud_z + 0.45 * motion_z`, smoothed, optionally multiplied by HUD presence. Peaks are greedily picked with a minimum gap. Can optionally cut 9:16 clips with blurred background.

**What works:**
- Audio loudness extraction ✅
- Motion energy extraction ✅  
- HUD-based cutscene demotion (game-specific) ✅
- Peak picking with greedy suppression ✅
- Basic clip cutting with 9:16 blur-behind ✅
- `candidates.json` output ✅

**What is broken or placeholder:**
- ❌ No YouTube download — requires a local file
- ❌ No heatmap (Most Replayed) signal
- ❌ No chat replay / message-rate signal
- ❌ No transcript / speech analysis (no Whisper)
- ❌ No scene-change detection
- ❌ No LLM re-ranking
- ❌ Hardcoded signal weights (0.55/0.45), not configurable
- ❌ No word-boundary snapping — clips can start/end mid-word or in dead air
- ❌ No "hook" optimization — first 2 seconds not checked
- ❌ No config.yaml — everything is CLI args or constants
- ❌ No `.env` loading — no dotenv usage
- ❌ No `gameclip.py` found anywhere — cannot delegate caption rendering
- ❌ No evaluation framework (no labels.csv, no precision/recall)
- ❌ No unit tests
- ❌ No caching of any intermediate results
- ❌ No progress logging
- ❌ No `python -m shorts` package structure
- ❌ No `.gitignore`

### 2. `out/candidates.json` — Sample output
12 candidates from a ~52-min video. All clips are exactly 20.0s (minimum), all have `hud: 1.0`. No transcript snippets, no per-signal breakdown beyond loudness_z and motion_z. No reason field.

### 3. `.env` — API keys
Contains `GROQ_API_KEY`, `GROQ_MODEL`, `WHISPER_MODEL=small`, `WHISPER_DEVICE=auto`. Not loaded by any code.

## Data Flow (current)
```
Local .mp4 → ffmpeg (audio PCM) → numpy RMS → loudness z-scores
           → ffmpeg (tiny RGB)  → numpy diff → motion z-scores
                                → blue-pixel  → HUD mask
           → weighted sum → smooth → greedy peak pick → candidates.json
                                                       → (optional) ffmpeg cut → clips/
```

## Data Flow (target)
```
YouTube URL or local file
  → yt-dlp download + cache
  → yt-dlp info JSON → heatmap signal, chat replay → chat-rate signal
  → ffmpeg audio → numpy loudness (jumps, peaks, silence-then-burst)
  → faster-whisper → word timestamps → exclamations, hype words, speech rate, laughter
  → ffmpeg scdet / PySceneDetect → scene-change bursts
  → all signals normalized (percentile/robust z-score)
  → weighted combination (config.yaml, missing-signal renormalization)
  → peak picking with minimum separation
  → word-boundary snapping (start/end on sentence/silence gaps)
  → hook validation (first 2s must have action)
  → (optional) Groq LLM re-rank top ~25 candidates
  → candidates.json (full metadata)
  → 6-frame preview strips
  → gameclip.py subprocess for top N → clips/
  → eval command against labels.csv
```

## Environment
- **OS:** Windows 11
- **Python:** 3.15 (venv)
- **Installed packages:** numpy 2.5.4, pip only
- **External tools:** ffmpeg 9.0.2 ✅, ffprobe ✅, yt-dlp ❌ (not on PATH)
- **gameclip.py:** ❌ NOT FOUND — user says "if not in the project, stop and tell me"

> [!CAUTION]
> **`gameclip.py` is not present in the project.** The user's instructions say: "If gameclip.py is not in the project, stop and tell me. Do not write your own caption renderer." This must be resolved before the render step can work.

## What Needs to Be Built
1. Package structure (`shorts/` module with `__main__.py`)
2. YouTube download with yt-dlp + caching
3. Heatmap and chat-rate signal extraction from yt-dlp info JSON
4. Enhanced audio analysis (loudness jumps, peaks, silence-burst)
5. Transcript via faster-whisper with word timestamps
6. Speech analysis (exclamations, hype words, speech rate, laughter)
7. Visual scene-change detection
8. Signal normalization (percentile / robust z-score)
9. Configurable weights via config.yaml with missing-signal renormalization
10. Word-boundary snapping for clip edges
11. Hook validation (first 2s quality check)
12. Groq LLM re-ranking with structured JSON output
13. Preview strip generation (6 frames per candidate)
14. Integration with gameclip.py for rendering
15. Evaluation framework with precision@10, recall, ablation
16. Unit tests for boundary snapping and normalization
17. Caching for downloads, transcripts, audio features
18. `.gitignore`
