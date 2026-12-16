# Project status

The project is a Python gameplay-short generator with a CLI pipeline and a local review dashboard. The dashboard is launched with `python -m shorts ui` and stores its jobs and generated artifacts under `out/jobs/`.

## Pipeline

1. Accept a YouTube URL or local video.
2. Download/cache a source, preferring the best available stream up to 1440p. If a cached source is below 720p while yt-dlp reports a higher format, the cached copy is replaced.
3. Extract available YouTube replay heatmap and live-chat signals, audio features, timestamped speech, and visual motion/scene-change features.
4. Normalize and combine available signals, select non-overlapping candidates, snap boundaries, and check the opening hook.
5. Optionally re-rank candidates with Groq; fall back to signal-only ordering when Groq is unavailable or errors.
6. Generate candidate preview strips and show scores/reasons in the dashboard.
7. Render only the user's selected moments through the existing `gameclip.py`, retaining actual word timestamps for captions.
8. Mark successful MP4s ready to download and upload manually.

The dashboard supports per-video Pause/Resume at safe checkpoints. Transcription reports progress and checks for pause requests between segments; render checks between clips. A pause within a running process continues from the same segment after Resume. If the dashboard restarts during transcription, that transcription stage starts over because partial Whisper transcripts are not checkpointed; earlier signal caches remain reusable. Render resumes reuse finished clips and retry an interrupted clip.

## Main code

- `shorts/__main__.py` — CLI commands (`pick`, `eval`, `ui`) and pipeline orchestration.
- `shorts/ui.py`, `shorts/ui.html` — local HTTP dashboard, job state, progress display, selection, and render requests.
- `shorts/download.py` — yt-dlp downloads, cache handling, heatmap and chat retrieval.
- `shorts/signals/` — audio, chat, heatmap, transcript, visual analysis, and LLM re-ranking.
- `shorts/picker.py`, `shorts/boundary.py` — signal ranking, candidate construction, and clip-edge handling.
- `shorts/render.py`, `gameclip.py` — render selected clips as 1080×1920 videos.
- `shorts/evaluate.py` — compare candidate outputs with `labels.csv`.

## Remaining work

- Inspect dashboard and end-to-end output on representative high-resolution VODs.
- Calibrate facecam/game crops for the actual stream sources; automatic crop is a starting point.
- Evaluate ranking with a broader labeled dataset and tune weights from results.
- Review the selected YouTube channel and visibility before each upload; the app currently uses the first channel returned by Google.
- A 1080×1920 output cannot recover detail from a low-resolution source.
