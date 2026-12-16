"""Small local dashboard for running the clip pipeline and rendering picks."""
from __future__ import annotations

import json
import ipaddress
import logging
import mimetypes
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

from .control import wait_if_paused
from .render import RENDER_LAYOUT_VERSION, auto_cam_rect, render_clip
from .config import load_config
from .hooks import HOOK_VERSION, select_hook_from_cached_signals
from .planning import prepare_edit_plan, validate_rendered_clip
from .content_profile import CATEGORIES, LAYOUTS, DEFAULT_LAYOUT, classify_content, resolve_layout
from .utils import cache_dir

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"
JOB_ROOT = OUT / "jobs"
DB_PATH = OUT / "ui_jobs.json"
LOG = logging.getLogger("shorts.ui")
PHASES = [
    ("source", "Check source"),
    ("download", "Download video"),
    ("category", "Confirm content format"),
    ("heatmap", "Read replay heatmap"),
    ("chat", "Read live chat"),
    ("audio", "Analyze audio"),
    ("transcript", "Transcribe speech"),
    ("visual", "Analyze visuals"),
    ("signals", "Find and score moments"),
    ("rerank", "Re-rank candidates"),
    ("previews", "Build previews"),
    ("selection", "Choose shorts"),
    ("planning", "Plan hook, ending and copy"),
    ("render", "Render selected shorts"),
    ("upload", "Ready to upload"),
]
PHASE_IDS = [item[0] for item in PHASES]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _elapsed_label(seconds: int) -> str:
    hours, remainder = divmod(max(0, seconds), 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes}:{seconds:02d}"


def _new_steps() -> list[dict]:
    return [{"id": key, "title": title, "status": "pending"} for key, title in PHASES]


class JobManager:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.jobs: dict[str, dict] = {}
        self.futures = {}
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="shorts-pipeline")
        OUT.mkdir(parents=True, exist_ok=True)
        JOB_ROOT.mkdir(parents=True, exist_ok=True)
        if DB_PATH.exists():
            try:
                self.jobs = json.loads(DB_PATH.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                self.jobs = {}
    def recover_interrupted(self) -> None:
        """Mark old in-flight jobs only after this process owns the server port."""
        changed = False
        with self.lock:
            for job in self.jobs.values():
                pause_file = JOB_ROOT / job["id"] / "pause.request"
                if job.get("status") in ("queued", "paused", "pause_requested") or (
                    job.get("status") in ("processing", "rendering") and pause_file.exists()
                ):
                    job["status"] = "paused"
                    job["resume_after_restart"] = True
                    job["message"] = "This video is paused. Resume it when you are ready."
                    job["updated_at"] = _now()
                    changed = True
                elif job.get("status") == "failed" and not job.get("candidates"):
                    # The CLI saves scored candidates before making preview strips.
                    # Recover those scores if a later output step failed.
                    job_dir = JOB_ROOT / job["id"]
                    candidates_path = job_dir / "candidates.json"
                    source_path = job_dir / "source.json"
                    try:
                        if candidates_path.exists() and source_path.exists():
                            candidates = json.loads(candidates_path.read_text(encoding="utf-8"))
                            source_meta = json.loads(source_path.read_text(encoding="utf-8"))
                            for candidate in candidates:
                                rank = int(candidate.get("rank", 0))
                                preview = job_dir / "previews" / f"preview_{rank:02d}.jpg"
                                candidate["preview_url"] = (
                                    f"/files/{job['id']}/previews/{preview.name}" if preview.exists() else None
                                )
                                candidate.setdefault("render_status", "not_requested")
                                candidate.setdefault("clip_url", None)
                                candidate.setdefault("selected", False)
                            job["candidates"] = candidates
                            job["video_path"] = source_meta.get("video_path", "")
                            job["title"] = source_meta.get("title") or job.get("title")
                            for stage in ("signals", "rerank"):
                                for step in job.get("steps", []):
                                    if step.get("id") == stage and step.get("status") == "failed":
                                        step["status"] = "complete"
                                        step["message"] = "Scored candidates recovered from disk"
                            if not job.get("failure_stage"):
                                job["failure_stage"] = "analysis"
                            job["message"] = (
                                f"Recovered {len(candidates)} scored moments from disk. "
                                "Some previews may be missing; retry analysis to rebuild them."
                            )
                            job["updated_at"] = _now()
                            changed = True
                    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
                        LOG.warning("Could not recover saved candidates for %s: %s", job.get("id"), exc)
                elif job.get("status") in ("preflighting", "queued", "processing", "rendering", "planning"):
                    # A render can finish its MP4 just before the dashboard is
                    # stopped, leaving the JSON status stale. Recover valid
                    # files before exposing the interrupted job so they appear
                    # as ready clips and retries can skip them.
                    if job.get("phase") == "render":
                        for candidate in job.get("candidates", []):
                            rank = int(candidate.get("rank", 0))
                            output = JOB_ROOT / job["id"] / "clips" / f"clip_{rank:02d}.mp4"
                            if not output.is_file() or output.stat().st_size < 100_000:
                                continue
                            try:
                                probe = subprocess.run(
                                    ["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                     "-of", "default=noprint_wrappers=1:nokey=1", str(output)],
                                    capture_output=True, text=True, timeout=12,
                                )
                                valid = probe.returncode == 0 and float(probe.stdout.strip()) > 0
                            except (OSError, ValueError, subprocess.TimeoutExpired):
                                valid = False
                            if valid:
                                candidate["render_status"] = "ready"
                                candidate["render_message"] = "Recovered rendered video from disk"
                                candidate["clip_url"] = f"/files/{job['id']}/clips/{output.name}"
                    interrupted_status = job.get("status")
                    job["status"] = "interrupted"
                    job["failure_stage"] = (
                        "preflight" if interrupted_status == "preflighting" else
                        "render" if job.get("phase") == "render" else
                        "planning" if job.get("phase") == "planning" else "analysis"
                    )
                    job["message"] = "The dashboard restarted during this video. Resume planning or rendering when ready."
                    job["updated_at"] = _now()
                    changed = True
            if changed:
                self._save()
        # Re-attach thumbnail uploads that were still waiting for YouTube to
        # finish processing when the dashboard last closed.
        with self.lock:
            pending_thumbnails = []
            for job in self.jobs.values():
                for candidate in job.get("candidates", []):
                    if candidate.get("youtube_thumbnail_status") != "processing":
                        continue
                    rank = int(candidate.get("rank", 0))
                    package = candidate.get("packaging", {})
                    index = int(package.get("thumbnail_index", 0))
                    image_path = JOB_ROOT / job["id"] / "thumbnails" / f"clip_{rank:02d}" / f"thumbnail_{index + 1}.jpg"
                    video_id = candidate.get("youtube_video_id")
                    if video_id and image_path.is_file():
                        pending_thumbnails.append((job["id"], rank, video_id, image_path))
        for job_id, rank, video_id, image_path in pending_thumbnails:
            threading.Thread(
                target=_apply_uploaded_thumbnail, args=(job_id, rank, video_id, image_path),
                name=f"youtube-thumbnail-{rank}", daemon=True,
            ).start()

    def _save(self) -> None:
        # Unique temp names prevent separate dashboard launches from colliding.
        tmp = DB_PATH.with_name(f"{DB_PATH.stem}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
        tmp.write_text(json.dumps(self.jobs, ensure_ascii=False, indent=2), encoding="utf-8")
        try:
            for attempt in range(6):
                try:
                    tmp.replace(DB_PATH)
                    return
                except PermissionError as exc:
                    if attempt == 5:
                        LOG.warning(
                            "Dashboard state file is still locked after retries; "
                            "keeping this update in memory until the next save: %s", exc,
                        )
                        return
                    time.sleep(0.1 * (attempt + 1))
        finally:
            tmp.unlink(missing_ok=True)

    def public(self, job: dict) -> dict:
        result = json.loads(json.dumps(job))
        result.pop("video_path", None)
        return result

    def update(self, job_id: str, **values) -> None:
        with self.lock:
            job = self.jobs[job_id]
            job.update(values)
            job["updated_at"] = _now()
            self._save()

    def step(self, job_id: str, step_id: str, status: str, message: str | None = None) -> None:
        with self.lock:
            job = self.jobs[job_id]
            for step in job["steps"]:
                if step["id"] == step_id:
                    step["status"] = status
                    if message:
                        step["message"] = message
                    break
            job["updated_at"] = _now()
            self._save()

    def create(self, source: str, top: int) -> dict:
        job_id = uuid.uuid4().hex[:12]
        job = {
            "id": job_id,
            "source": source,
            "title": source.rsplit("/", 1)[-1][:100] or source,
            "status": "queued",
            "phase": "queued",
            "message": "Waiting for the pipeline to start.",
            "top": top,
            "steps": _new_steps(),
            "candidates": [],
            "created_at": _now(),
            "updated_at": _now(),
        }
        with self.lock:
            self.jobs[job_id] = job
            self._save()
        self.futures[job_id] = self.pool.submit(self._preflight, job_id)
        return self.public(job)

    def _preflight(self, job_id: str) -> None:
        """Download/cache the source, classify sampled frames, then wait for user confirmation."""
        with self.lock:
            job = self.jobs.get(job_id)
            if not job:
                return
            source = job["source"]
        self.update(job_id, status="preflighting", phase="download",
                    message="Preparing the source and sampling frames for content recognition…")
        self.step(job_id, "source", "active", "Checking source video")
        self.step(job_id, "download", "active", "Downloading or reusing cached source")
        try:
            from .download import download_video
            video_path, info = download_video(source, cache_dir(ROOT))
            title = (info or {}).get("title") or Path(video_path).stem
            self.step(job_id, "source", "complete", "Source is readable")
            self.step(job_id, "download", "complete", "Source is ready")
            self.step(job_id, "category", "active", "Classifying sampled source frames")
            content_dir = JOB_ROOT / job_id / "content"
            profile, sheet = classify_content(Path(video_path), title, content_dir)
            if sheet:
                profile["contact_sheet_url"] = f"/files/{job_id}/content/{sheet}"
            self.update(job_id, video_path=str(video_path), title=title,
                        content_profile=profile, status="awaiting_category",
                        phase="category", message="Confirm the suggested content category and layout before analysis.")
            self.step(job_id, "category", "active", "Waiting for your confirmation")
        except BaseException as exc:
            if isinstance(exc, KeyboardInterrupt):
                raise
            if isinstance(exc, RuntimeError):
                LOG.error("Source preflight failed for %s: %s", job_id, exc)
            else:
                LOG.exception("Source preflight failed for %s", job_id)
            self.update(job_id, status="failed", phase="failed", failure_stage="preflight",
                        message=str(exc) or "Source preflight failed.")
            self.step(job_id, "category", "failed", str(exc)[:180])

    def confirm_category(self, job_id: str, category: str, layout: str) -> dict | None:
        """Persist the user's category/layout choice, then queue full analysis."""
        if category not in CATEGORIES:
            raise ValueError("Choose a supported content category.")
        if layout not in LAYOUTS:
            raise ValueError("Choose a supported render layout.")
        if category != "gaming" and layout == "gameplay_split":
            raise ValueError("The gameplay split is only available for gaming videos.")
        with self.lock:
            job = self.jobs.get(job_id)
            if not job:
                return None
            if job.get("status") != "awaiting_category":
                raise ValueError("This video is not waiting for category confirmation.")
            profile = dict(job.get("content_profile") or {})
            profile.update({"category": category, "layout": layout,
                            "confirmed": True, "needs_manual_choice": False})
            job["content_profile"] = profile
            job["status"] = "queued"
            job["phase"] = "source"
            job["message"] = "Category confirmed. Full moment analysis queued."
            job["updated_at"] = _now()
            self._save()
            self.step(job_id, "category", "complete", f"Confirmed as {category} · {layout}")
            self.futures[job_id] = self.pool.submit(self._analyze, job_id)
            return self.public(job)

    def retry_analysis(self, job_id: str) -> dict | None:
        """Restart failed analysis while reusing the downloaded source and caches."""
        with self.lock:
            job = self.jobs.get(job_id)
            if not job:
                return None
            if job.get("status") not in ("failed", "interrupted"):
                raise ValueError("Only failed or interrupted analysis can be retried.")
            if job.get("failure_stage") == "render":
                raise ValueError("This job failed while rendering. Use Retry rendering to continue it.")
            retry_preflight = job.get("failure_stage") == "preflight"
            (JOB_ROOT / job_id / "pause.request").unlink(missing_ok=True)
            # Do not mistake a previous attempt's saved candidates for the
            # output of a retry that fails before reaching candidate scoring.
            (JOB_ROOT / job_id / "candidates.json").unlink(missing_ok=True)
            job["status"] = "queued"
            job["phase"] = "queued"
            job["message"] = "Analysis retry queued. Cached work will be reused where possible."
            job["steps"] = _new_steps()
            job["candidates"] = []
            job.pop("error_phase", None)
            job.pop("pending_render", None)
            job["failure_stage"] = "analysis"
            job["updated_at"] = _now()
            self._save()
            target = self._preflight if retry_preflight else self._analyze
            self.futures[job_id] = self.pool.submit(target, job_id)
            return self.public(job)

    def retry_render(self, job_id: str) -> dict | None:
        """Retry a failed render, keeping already completed clips intact."""
        with self.lock:
            job = self.jobs.get(job_id)
            if not job:
                return None
            pending = job.get("pending_render")
            if job.get("status") not in ("failed", "interrupted") or not pending:
                raise ValueError("There is no failed render to retry for this video.")
            if job.get("failure_stage") != "render":
                raise ValueError("This video did not fail during rendering.")
            for candidate in job.get("candidates", []):
                if int(candidate.get("rank", 0)) in pending["ranks"] and candidate.get("render_status") != "ready":
                    candidate["render_status"] = "queued"
                    candidate["selected"] = True
            job["status"] = "queued"
            job["phase"] = "render"
            job["failure_stage"] = "render"
            job["message"] = "Render retry queued. Completed clips will be reused."
            job["updated_at"] = _now()
            self._save()
            self.futures[job_id] = self.pool.submit(
                self._render, job_id, pending["ranks"], pending["cam_rect"], pending["game_rect"]
            )
            return self.public(job)

    def request_pause(self, job_id: str) -> dict | None:
        with self.lock:
            job = self.jobs.get(job_id)
            if not job:
                return None
            if job.get("status") not in ("queued", "processing", "rendering"):
                raise ValueError("This video is not currently doing work that can be paused.")
            pause_file = JOB_ROOT / job_id / "pause.request"
            pause_file.parent.mkdir(parents=True, exist_ok=True)
            pause_file.touch(exist_ok=True)
            job["paused_from"] = job.get("status")
            job["status"] = "pause_requested"
            job["message"] = "Pause requested. The current step will finish before the job waits."
            job["updated_at"] = _now()
            self._save()
            return self.public(job)

    def request_resume(self, job_id: str) -> dict | None:
        with self.lock:
            job = self.jobs.get(job_id)
            if not job:
                return None
            if job.get("status") not in ("paused", "pause_requested"):
                raise ValueError("This video is not paused.")
            pause_file = JOB_ROOT / job_id / "pause.request"
            pause_file.unlink(missing_ok=True)
            previous = job.pop("paused_from", "processing")
            restart_worker = job.pop("resume_after_restart", False)
            if restart_worker:
                if job.get("phase") == "render" and job.get("pending_render"):
                    pending = job["pending_render"]
                    job["status"] = "rendering"
                    self.futures[job_id] = self.pool.submit(
                        self._render, job_id, pending["ranks"], pending["cam_rect"], pending["game_rect"]
                    )
                else:
                    job["status"] = "processing"
                    self.futures[job_id] = self.pool.submit(self._analyze, job_id)
            else:
                if previous in ("queued", "pause_requested", "paused"):
                    previous = "processing"
                job["status"] = previous
            job["message"] = "Resuming the video job…"
            job["updated_at"] = _now()
            phase = job.get("phase")
            if phase in PHASE_IDS:
                step = next(s for s in job["steps"] if s["id"] == phase)
                if step["status"] == "paused":
                    step["status"] = "active"
            self._save()
            return self.public(job)

    def _log_progress(self, job_id: str, line: str) -> None:
        low = line.lower()
        with self.lock:
            job = self.jobs[job_id]
        if "paused at " in low:
            phase = job.get("phase")
            for phase_id, clue in (
                ("source", "starting analysis"),
                ("download", "downloading the source"),
                ("heatmap", "source download"),
                ("heatmap", "replay heatmap"),
                ("chat", "live chat"),
                ("audio", "audio analysis"),
                ("transcript", "speech transcription"),
                ("visual", "visual analysis"),
                ("signals", "scoring and candidate selection"),
                ("rerank", "candidate re-ranking"),
                ("previews", "generating previews"),
                ("render", "rendering candidate"),
            ):
                if clue in low:
                    phase = phase_id
                    break
            self.update(job_id, status="paused", message=line.split("[INFO]", 1)[-1].strip())
            if phase in PHASE_IDS:
                self.step(job_id, phase, "paused", "Waiting for you to resume")
            return
        if "resuming at " in low:
            phase = job.get("phase")
            self.update(job_id, message="Resuming the video job…")
            if phase in PHASE_IDS:
                self.step(job_id, phase, "active", "Resumed by you")
            return
        download_pct = re.search(r"\[download\].*?(\d{1,3}(?:\.\d+)?)%", low)
        if download_pct and job.get("phase") == "download":
            self.update(job_id, message=f"Downloading source video… {round(float(download_pct.group(1)))}%")
            return
        if "fetching video info" in low:
            self.step(job_id, "source", "active", "Reading video details")
            self.update(job_id, phase="source", message="Checking the source video…")
        elif "downloading video" in low or "downloading the best available" in low:
            self.step(job_id, "source", "complete")
            self.step(job_id, "download", "active", "Downloading the highest available source quality")
            self.update(job_id, phase="download", message="Downloading video…")
        elif "downloaded:" in low:
            self.step(job_id, "download", "complete", "Source video downloaded and checked")
            self.update(job_id, phase="audio", message="Source is ready; analyzing moments…")
        elif "using cached download" in low:
            self.step(job_id, "source", "complete")
            self.step(job_id, "download", "complete", "Using cached source")
            self.update(job_id, phase="audio", message="Source is ready; analyzing moments…")
        elif "checking youtube replay heatmap" in low:
            self.step(job_id, "heatmap", "active", "Checking for Most Replayed data")
        elif "heatmap signal extracted" in low:
            self.step(job_id, "heatmap", "complete", "Replay heatmap found")
        elif "no heatmap data found" in low or "heatmap data was all zeros" in low:
            self.step(job_id, "heatmap", "skipped", "No replay heatmap available")
        elif "checking youtube live chat replay" in low:
            self.step(job_id, "chat", "active", "Checking for live chat replay")
        elif "chat signal extracted" in low:
            self.step(job_id, "chat", "complete", "Chat activity signal found")
        elif "no live chat replay" in low or "could not download live chat" in low or "chat replay too sparse" in low:
            reason = line.partition("(")[2].rstrip(")") if "(" in line else ""
            detail = f"No usable live chat replay{': ' + reason if reason else ''}"
            self.step(job_id, "chat", "skipped", detail)
        elif "extracting audio signal" in low:
            self.step(job_id, "audio", "active", "Measuring loudness and reaction bursts")
            self.update(job_id, phase="audio", message="Analyzing audio…")
        elif "using cached audio" in low:
            self.step(job_id, "audio", "complete", "Reused cached analysis")
        elif "audio signal extracted" in low:
            self.step(job_id, "audio", "complete", "Audio analysis is ready")
        elif "transcribing with" in low:
            self.step(job_id, "transcript", "active", "Creating timestamped speech transcript")
            self.update(job_id, phase="transcript", message="Transcribing speech…")
        elif "transcribed " in low or "using cached transcript" in low:
            self.step(job_id, "transcript", "complete", "Speech timestamps are ready")
        elif "detected language" in low:
            match = re.search(r"detected language(?: \(pcm\))?:\s*(.+)", line, re.IGNORECASE)
            language = match.group(1).strip() if match else "language detected"
            self.step(job_id, "transcript", "active", f"Transcription still running · {language}")
            self.update(job_id, phase="transcript", message="Transcribing speech…")
        elif "transcription progress:" in low:
            match = re.search(r"transcription progress:\s*(\d+)/(\d+)s\s*\(([\d.]+)%\)", low)
            if match:
                position, duration, percent = match.groups()
                self.step(job_id, "transcript", "active", f"Transcription {percent}% complete")
                self.update(
                    job_id, phase="transcript",
                    message=(f"Transcribing speech… {percent}% "
                             f"({_elapsed_label(int(position))} of {_elapsed_label(int(duration))})"),
                )
            else:
                self.step(job_id, "transcript", "active", line.split("Transcription progress:", 1)[-1].strip())
        elif "extracting visual signal" in low:
            self.step(job_id, "visual", "active", "Measuring gameplay motion and scene changes")
            self.update(job_id, phase="visual", message="Analyzing video frames…")
        elif "using cached visual" in low or "visual signal extracted" in low:
            self.step(job_id, "visual", "complete", "Visual analysis is ready")
        elif "no motion data extracted" in low:
            self.step(job_id, "visual", "skipped", "No video frames were decoded for visual analysis")
        elif "signals available" in low:
            for signal, phase in (("heatmap", "heatmap"), ("chat_rate", "chat"),
                                  ("audio", "audio"), ("transcript", "transcript"), ("visual", "visual")):
                quoted = f"'{signal}'" in low or f'"{signal}"' in low
                if quoted:
                    self.step(job_id, phase, "complete", "Signal available")
                else:
                    with self.lock:
                        existing = next(s["status"] for s in self.jobs[job_id]["steps"] if s["id"] == phase)
                    if existing == "pending":
                        self.step(job_id, phase, "skipped", "No signal available")
            self.step(job_id, "signals", "active", "Combining available signals")
            self.step(job_id, "download", "complete")
            self.update(job_id, phase="signals", message="Scoring candidate moments…")
        elif "combining signals" in low or "found " in low and "raw peaks" in low:
            self.step(job_id, "signals", "active", "Ranking promising moments")
            self.update(job_id, phase="signals", message="Finding the strongest moments…")
        elif "built " in low and " candidates after boundary snapping" in low:
            self.step(job_id, "signals", "complete", "Candidate moments scored")
        elif "no signals could be extracted" in low:
            self.step(job_id, "signals", "failed", "No usable analysis signals were available")
        elif "starting candidate re-ranking" in low or "re-ranking top" in low:
            self.step(job_id, "rerank", "active", "Reviewing the strongest candidates")
            self.update(job_id, phase="rerank", message="Re-ranking candidates…")
        elif "re-ranking succeeded" in low or "using signal-only ranking" in low or "re-ranking failed" in low or "re-ranking disabled" in low:
            self.step(job_id, "rerank", "complete", "Candidate ranking is ready")
        elif "generating candidate preview" in low:
            self.step(job_id, "previews", "active", "Making contact sheets for review")
            self.update(job_id, phase="previews", message="Creating previews…")
        elif "preview strips generated:" in low:
            match = re.search(r"preview strips generated:\s*(\d+)/(\d+)", low)
            if match:
                count, total = (int(value) for value in match.groups())
                if total == 0:
                    self.step(job_id, "previews", "skipped", "No candidates to preview")
                elif count == total:
                    self.step(job_id, "previews", "complete", f"All {total} previews are ready")
                elif count > 0:
                    self.step(job_id, "previews", "complete", f"{count} of {total} previews are ready")
                else:
                    self.step(job_id, "previews", "failed", "FFmpeg could not build any candidate previews")

    def _analyze(self, job_id: str) -> None:
        with self.lock:
            job = self.jobs[job_id]
            source, top = job["source"], job["top"]
        self.update(job_id, status="processing", phase="source", message="Starting video analysis…")
        self.step(job_id, "source", "active")
        job_dir = JOB_ROOT / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        profile = job.get("content_profile") or {}
        command = [
            sys.executable, "-u", "-m", "shorts", "pick", source,
            "--top", str(top), "--output-dir", str(job_dir),
            "--control-file", str(job_dir / "pause.request"),
            "--category", str(profile.get("category", "gaming")),
            "--layout", str(profile.get("layout", "gameplay_split")),
        ]
        child_env = os.environ.copy()
        child_env["PYTHONIOENCODING"] = "utf-8:replace"
        child_env["PYTHONUTF8"] = "1"
        try:
            process = subprocess.Popen(
                command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", bufsize=1, env=child_env,
            )
            tail = ""
            assert process.stdout is not None
            for line in process.stdout:
                line = line.strip()
                if line:
                    tail = line
                    LOG.info("[%s] %s", job_id, line)
                    self._log_progress(job_id, line)
                    self.update(job_id, last_log=line[-350:])
            code = process.wait()
            if code != 0:
                raise RuntimeError(tail or f"Pipeline exited with code {code}")
            candidates_path = job_dir / "candidates.json"
            candidates = json.loads(candidates_path.read_text(encoding="utf-8"))
            source_meta = json.loads((job_dir / "source.json").read_text(encoding="utf-8"))
            video_path = source_meta.get("video_path", "")
            resolution = ""
            if video_path:
                probe = subprocess.run(
                    ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                     "stream=width,height", "-of", "json", video_path],
                    capture_output=True, text=True, timeout=20,
                )
                if probe.returncode == 0:
                    streams = json.loads(probe.stdout).get("streams", [])
                    if streams:
                        stream = streams[0]
                        resolution = f"{stream['width']}×{stream['height']}"
            for candidate in candidates:
                rank = int(candidate.get("rank", 0))
                source_preview = job_dir / "previews" / f"preview_{rank:02d}.jpg"
                candidate["preview_url"] = f"/files/{job_id}/previews/{source_preview.name}" if source_preview.exists() else None
                candidate["render_status"] = "not_requested"
                candidate["clip_url"] = None
                candidate["selected"] = False
            # The CLI persists its candidate JSON before the dashboard adds UI state.
            candidates_path.write_text(json.dumps(candidates, ensure_ascii=False, indent=2), encoding="utf-8")
            message = f"Found {len(candidates)} moments. Select the ones you want rendered."
            if resolution:
                message += f" Source: {resolution}."
                if int(stream["height"]) < 720:
                    message += " This source is below 720p, so the rendered short will have limited detail."
            self.update(job_id, video_path=video_path, source_resolution=resolution,
                        title=source_meta.get("title") or job.get("title"), candidates=candidates,
                        status="ready", phase="selection", message=message, failure_stage=None)
            for phase in ("source", "download", "heatmap", "chat", "audio", "transcript", "visual", "signals", "rerank", "previews"):
                with self.lock:
                    state = next(s["status"] for s in self.jobs[job_id]["steps"] if s["id"] == phase)
                if state in ("pending", "active"):
                    self.step(job_id, phase, "complete" if phase in ("source", "download", "signals", "rerank", "previews") else "skipped")
            self.step(job_id, "selection", "active", "Choose clips to render")
        except Exception as exc:
            LOG.exception("Video analysis failed for %s", job_id)
            self.update(job_id, status="failed", phase="failed", failure_stage="analysis", message=str(exc))
            # Only fail a step that is active. Completed stages stay completed.
            with self.lock:
                active_step = next((s["id"] for s in self.jobs[job_id]["steps"]
                                    if s["status"] == "active"), None)
            if active_step:
                self.step(job_id, active_step, "failed", str(exc)[:180])

    def render(self, job_id: str, ranks: list[int], cam_rect: str, game_rect: str | None) -> None:
        self.futures[job_id] = self.pool.submit(self._render, job_id, ranks, cam_rect, game_rect)

    def plan(self, job_id: str, ranks: list[int], cam_rect: str, game_rect: str | None) -> None:
        self.futures[job_id] = self.pool.submit(self._plan, job_id, ranks, cam_rect, game_rect)

    def _plan(self, job_id: str, ranks: list[int], cam_rect: str, game_rect: str | None) -> None:
        with self.lock:
            job = self.jobs.get(job_id)
            if not job or not job.get("video_path"):
                return
            video_path = Path(job["video_path"])
            candidates = job["candidates"]
        try:
            if not video_path.exists():
                raise FileNotFoundError(f"Source video not found: {video_path}")
            self._video_dimensions(video_path)
            clip_dir = JOB_ROOT / job_id / "clips"
            clip_dir.mkdir(parents=True, exist_ok=True)
            cfg = load_config()
            profile = job.get("content_profile") or {}
            category = profile.get("category", "gaming")
            source_layout = profile.get("layout", DEFAULT_LAYOUT.get(category, "full_frame"))
            self.update(job_id, status="planning", phase="planning",
                        message=f"Planning {len(ranks)} selected Short(s) before rendering…")
            self.step(job_id, "selection", "complete", f"{len(ranks)} clips selected")
            self.step(job_id, "planning", "active", "Reviewing hooks, payoff, captions and upload copy")
            for rank in ranks:
                candidate = next((c for c in candidates if int(c.get("rank", 0)) == rank), None)
                if candidate is None:
                    continue
                if not isinstance(candidate.get("hook_segment"), dict):
                    candidate["hook_segment"] = select_hook_from_cached_signals(
                        video_path, ROOT, float(candidate["start"]), float(candidate["end"]),
                        candidate.get("words", []), cfg,
                        duration=float(cfg.get("cutting", {}).get("hook_teaser_duration", 2.5)),
                    )
                candidate["render_status"] = "planning"
                candidate["render_message"] = "Transcribing and reviewing this Short…"
                candidate.pop("edit_plan", None)
                self.update(job_id, candidates=candidates)
                planned_cam = None
                facecam_note = None
                focus_x = 0.5
                has_facecam = None
                requested_layout = source_layout
                if category == "gaming" and requested_layout == "gameplay_split":
                    if cam_rect.strip().lower() == "auto":
                        try:
                            planned_cam = auto_cam_rect(video_path, float(candidate["start"]), float(candidate["end"]))
                            has_facecam = True
                        except (RuntimeError, ValueError) as exc:
                            has_facecam = False
                            facecam_note = "No facecam was detected in this selected moment; showing the full gameplay frame. " + str(exc)
                    else:
                        planned_cam = cam_rect
                        has_facecam = True
                elif requested_layout == "portrait_focus":
                    try:
                        face = auto_cam_rect(video_path, float(candidate["start"]), float(candidate["end"]))
                        x, y, w, h = (int(part) for part in face.split(":"))
                        source_width, _ = self._video_dimensions(video_path)
                        focus_x = max(0.0, min(1.0, (x + w / 2) / source_width))
                    except (RuntimeError, ValueError) as exc:
                        requested_layout = "full_frame"
                        facecam_note = "No stable subject position was detected; preserving the full source frame. " + str(exc)
                selected_layout = resolve_layout(category, requested_layout, has_facecam)
                if selected_layout == "gameplay_split" and planned_cam is None:
                    selected_layout = "full_frame"
                    facecam_note = facecam_note or "No webcam crop is available; preserving the full source frame."
                plan, words = prepare_edit_plan(video_path, candidate, clip_dir, cfg, category=category)
                if facecam_note:
                    plan["layout_note"] = facecam_note
                plan["content_category"] = category
                plan["render_layout"] = selected_layout
                plan["focus_x"] = focus_x
                candidate["content_category"] = category
                candidate["planned_cam_rect"] = planned_cam
                candidate["planned_game_rect"] = game_rect
                candidate["planned_layout"] = selected_layout
                candidate["planned_focus_x"] = focus_x
                candidate.update({
                    "edit_plan": plan,
                    "start": plan["start"], "end": plan["end"],
                    "length": plan["duration"],
                    "timestamp": f"{plan['start']:.2f}s – {plan['end']:.2f}s",
                    "transcript_snippet": plan["transcript"], "words": words,
                    "selected": True,
                })
                package = candidate.get("packaging") or {}
                if not package.get("manual_fields"):
                    try:
                        from .packaging import build_packaging
                        package = build_packaging(candidate, job.get("title", ""), category)
                        from .metadata import generate_metadata
                        package.update(generate_metadata(candidate))
                        package["ai_generated"] = True
                        package.pop("generation_note", None)
                    except Exception as exc:
                        LOG.warning("Planned AI package unavailable for %s rank %s: %s", job_id, rank, exc)
                        from .packaging import build_packaging
                        package = build_packaging(candidate, job.get("title", ""), category)
                        package["generation_note"] = "AI copy unavailable during planning; review or refresh before upload."
                    candidate["packaging"] = package
                candidate["render_status"] = "planned"
                candidate["render_message"] = "Plan ready. Review the hook, ending and upload copy before rendering."
                self.update(job_id, candidates=candidates,
                            message=f"Planned Short #{rank}; review it before rendering.")
            planned = all(
                c.get("edit_plan", {}).get("status") == "ready"
                for c in candidates if int(c.get("rank", 0)) in ranks
            )
            self.step(job_id, "planning", "complete" if planned else "failed",
                      "Review each plan, then render once" if planned else "One or more plans failed")
            self.update(job_id, status="complete" if planned else "failed",
                        phase="planning" if planned else "failed",
                        failure_stage=None if planned else "planning",
                        message="Review the planned hooks, endings and upload copy. Render when ready."
                        if planned else "Short planning failed; inspect the candidate error and retry.")
        except Exception as exc:
            LOG.exception("Short planning failed for %s", job_id)
            for candidate in candidates:
                if int(candidate.get("rank", 0)) in ranks and candidate.get("render_status") == "planning":
                    candidate["render_status"] = "failed"
                    candidate["render_message"] = str(exc)
                    if isinstance(candidate.get("edit_plan"), dict):
                        candidate["edit_plan"]["status"] = "failed"
            self.update(job_id, candidates=candidates, status="failed", phase="failed",
                        failure_stage="planning", message=str(exc))
            self.step(job_id, "planning", "failed", str(exc)[:180])

    def _render(self, job_id: str, ranks: list[int], cam_rect: str, game_rect: str | None) -> None:
        with self.lock:
            job = self.jobs.get(job_id)
            if not job or not job.get("video_path"):
                return
            video_path = Path(job["video_path"])
            candidates = job["candidates"]
        try:
            if not video_path.exists():
                raise FileNotFoundError(f"Source video not found: {video_path}")
            self._video_dimensions(video_path)
            clip_dir = JOB_ROOT / job_id / "clips"
            clip_dir.mkdir(parents=True, exist_ok=True)
            pause_file = JOB_ROOT / job_id / "pause.request"
            self.update(job_id, status="rendering", phase="render", message="Rendering selected shorts…")
            self.step(job_id, "selection", "complete", f"{len(ranks)} clips selected")
            self.step(job_id, "render", "active", "Preparing captions and encoding vertical videos")

            def pause_state(state: str, message: str) -> None:
                if state == "paused":
                    self.update(job_id, status="paused", phase="render", message=message)
                    self.step(job_id, "render", "paused", "Waiting for you to resume")
                else:
                    self.update(job_id, status="rendering", phase="render", message=message)
                    self.step(job_id, "render", "active", "Resumed by you")

            rendered_count = 0
            cfg = load_config()
            source_has_audio = self._video_has_audio(video_path)
            for rank in ranks:
                wait_if_paused(pause_file, f"before rendering short #{rank}", pause_state)
                candidate = next((c for c in candidates if int(c.get("rank", 0)) == rank), None)
                if candidate is None:
                    continue
                if not isinstance(candidate.get("hook_segment"), dict):
                    candidate["hook_segment"] = select_hook_from_cached_signals(
                        video_path, ROOT, float(candidate["start"]), float(candidate["end"]),
                        candidate.get("words", []), cfg,
                        duration=float(cfg.get("cutting", {}).get("hook_teaser_duration", 2.5)),
                    )
                plan = candidate.get("edit_plan") or {}
                if plan.get("status") != "ready" or not plan.get("words_file"):
                    candidate["render_status"] = "failed"
                    candidate["render_message"] = "Plan this Short and review its upload copy before rendering."
                    self.update(job_id, candidates=candidates)
                    continue
                planned_cam = candidate.get("planned_cam_rect") if "planned_cam_rect" in candidate else cam_rect
                game_rect = candidate.get("planned_game_rect") if candidate.get("planned_game_rect") is not None else game_rect
                layout = candidate.get("planned_layout", "gameplay_split")
                focus_x = float(candidate.get("planned_focus_x", 0.5))
                output = clip_dir / f"clip_{rank:02d}.mp4"
                was_ready = candidate.get("render_status") == "ready" and output.exists()
                if (
                    was_ready
                    and candidate.get("render_cam_rect") == planned_cam
                    and candidate.get("render_game_rect") == (game_rect or None)
                    and candidate.get("render_hook_version") == HOOK_VERSION
                    and candidate.get("render_layout_version") == RENDER_LAYOUT_VERSION
                    and candidate.get("render_layout") == layout
                ):
                    rendered_count += 1
                    continue
                rerender_words = clip_dir / plan["words_file"]
                if not rerender_words.is_file():
                    raise FileNotFoundError(f"Planned transcript is missing for Short #{rank}.")
                candidate["selected"] = True
                candidate["render_status"] = "rendering"
                candidate["render_message"] = "Preparing speech-matched captions"
                self.update(job_id, candidates=candidates, message=f"Rendering short #{rank}…")

                def render_progress(message: str) -> None:
                    candidate["render_message"] = message
                    self.update(job_id, candidates=candidates,
                                message=f"Rendering short #{rank}: {message}…")

                ok = render_clip(
                    gameclip_path=ROOT / "gameclip.py", video_path=video_path,
                    candidate=candidate, output_path=output, words_path=rerender_words,
                    cam_rect=planned_cam, game_rect=game_rect or None,
                    layout=layout, focus_x=focus_x,
                    python_exe=sys.executable, progress=render_progress,
                )
                if ok and output.exists():
                    qa = validate_rendered_clip(
                        output, float(plan["duration"]), require_audio=source_has_audio,
                    )
                    candidate["render_qa"] = qa
                    if not qa["passed"]:
                        raise RuntimeError("Rendered Short failed technical QA: " + "; ".join(qa["issues"]))
                    candidate["render_status"] = "ready"
                    candidate["render_message"] = "Rendered and ready to upload"
                    candidate["render_cam_rect"] = planned_cam
                    candidate["render_game_rect"] = game_rect or None
                    candidate["render_hook_version"] = HOOK_VERSION
                    candidate["render_layout_version"] = RENDER_LAYOUT_VERSION
                    candidate["render_layout"] = layout
                    candidate["render_qa"]["layout"] = layout
                    candidate["clip_url"] = f"/files/{job_id}/clips/{output.name}"
                    try:
                        from .packaging import build_packaging, create_thumbnails
                        package = candidate.get("packaging") or build_packaging(candidate, job.get("title", ""))
                        thumb_dir = JOB_ROOT / job_id / "thumbnails" / f"clip_{rank:02d}"
                        thumb_paths = create_thumbnails(
                            output, thumb_dir, package["title"], package.get("thumbnail_text")
                        )
                        package["thumbnails"] = [
                            f"/files/{job_id}/thumbnails/clip_{rank:02d}/{Path(path).name}"
                            for path in thumb_paths
                        ]
                        candidate["packaging"] = package
                        candidate.pop("packaging_error", None)
                    except Exception as exc:
                        LOG.warning("Packaging suggestions failed for %s rank %s: %s", job_id, rank, exc)
                        candidate["packaging_error"] = str(exc)
                    rendered_count += 1
                else:
                    candidate["render_status"] = "failed"
                    candidate["render_message"] = candidate.get("render_error") or (
                        "Render failed without an error detail. Check the dashboard terminal output."
                    )
                self.update(job_id, candidates=candidates)
                wait_if_paused(pause_file, f"after rendering short #{rank}", pause_state)
            wait_if_paused(pause_file, "before completing the render job", pause_state)
            ready = any(c.get("render_status") == "ready" for c in candidates)
            self.step(job_id, "render", "complete" if ready else "failed",
                      f"{rendered_count} short(s) ready" if ready else "No clips rendered")
            self.step(job_id, "upload", "complete" if ready else "pending",
                      "Download the MP4 to upload it" if ready else None)
            self.update(job_id, status="complete" if ready else "failed",
                        phase="upload" if ready else "failed",
                        failure_stage=None if ready else "render",
                        pending_render=None if ready else self.jobs[job_id].get("pending_render"),
                        message=f"{rendered_count} short(s) ready to upload." if ready else "Rendering failed for all selected clips.")
        except Exception as exc:
            LOG.exception("Rendering failed for %s", job_id)
            for candidate in candidates:
                if candidate.get("render_status") == "rendering":
                    candidate["render_status"] = "failed"
                    candidate["render_message"] = str(exc)
            self.update(job_id, candidates=candidates, status="failed", phase="failed",
                        failure_stage="render", message=str(exc))
            self.step(job_id, "render", "failed", str(exc)[:180])

    @staticmethod
    def _video_dimensions(path: Path) -> tuple[int, int]:
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=width,height", "-of", "json", str(path)], capture_output=True, text=True,
            timeout=20,
        )
        try:
            data = json.loads(probe.stdout)
        except json.JSONDecodeError as exc:
            raise ValueError("FFprobe could not read the source video. Retry analysis to download a valid video.") from exc
        streams = data.get("streams", [])
        if probe.returncode != 0 or not streams:
            raise ValueError("The source file has no readable video stream. Retry analysis to download a valid video.")
        return int(streams[0]["width"]), int(streams[0]["height"])

    @staticmethod
    def _video_has_audio(path: Path) -> bool:
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
             "stream=codec_type", "-of", "json", str(path)],
            capture_output=True, text=True, timeout=20,
        )
        if probe.returncode != 0:
            raise ValueError("FFprobe could not inspect the source audio stream.")
        try:
            return bool(json.loads(probe.stdout).get("streams", []))
        except json.JSONDecodeError as exc:
            raise ValueError("FFprobe returned invalid audio metadata.") from exc

    @staticmethod
    def _auto_cam_rect(path: Path) -> str:
        # Find the recurring facecam anywhere in the source; it remains visible
        # in the full-frame gameplay panel too.
        return auto_cam_rect(path)


MANAGER = JobManager()


def _apply_uploaded_thumbnail(job_id: str, rank: int, video_id: str, thumbnail_path: Path) -> None:
    try:
        from .youtube import set_thumbnail_when_ready
        set_thumbnail_when_ready(video_id, thumbnail_path)
        state, detail = "set", None
    except Exception as exc:
        LOG.warning("Could not apply YouTube thumbnail for %s rank %s: %s", job_id, rank, exc)
        state, detail = "failed", str(exc)
    with MANAGER.lock:
        job = MANAGER.jobs.get(job_id)
        candidate = next((c for c in job.get("candidates", [])
                          if int(c.get("rank", 0)) == rank), None) if job else None
        if candidate:
            candidate["youtube_thumbnail_status"] = state
            if detail:
                candidate["youtube_thumbnail_message"] = detail
            else:
                candidate.pop("youtube_thumbnail_message", None)
            MANAGER.update(job_id, candidates=job["candidates"])


class Handler(BaseHTTPRequestHandler):
    server_version = "ShortsDashboard/1.0"

    def log_message(self, fmt: str, *args) -> None:
        LOG.info("%s - %s", self.address_string(), fmt % args)

    def end_headers(self) -> None:
        # These headers apply to API responses and local media as well as the UI.
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        super().end_headers()

    def _local_host(self) -> bool:
        """Reject DNS-rebinding and non-local Host headers, including on GETs."""
        raw_host = self.headers.get("Host", "")
        try:
            parsed = urlparse("//" + raw_host)
            hostname = (parsed.hostname or "").lower().rstrip(".")
            port = parsed.port
        except ValueError:
            return False
        allowed_name = hostname == "localhost"
        if not allowed_name:
            try:
                allowed_name = ipaddress.ip_address(hostname).is_loopback
            except ValueError:
                return False
        expected_port = getattr(self.server, "server_port", None)
        return allowed_name and port in (None, expected_port)

    def _origin_allowed(self) -> bool:
        """Allow same-origin browser requests; absent Origin supports local CLI clients."""
        origin = self.headers.get("Origin")
        if not origin:
            return True
        try:
            parsed = urlparse(origin)
            origin_host = parsed.netloc
        except ValueError:
            return False
        return parsed.scheme == "http" and bool(origin_host) and origin_host.lower() == self.headers.get("Host", "").lower()

    def _json(self, data: object, code: int = 200) -> None:
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _body(self) -> dict:
        if self.headers.get_content_type() != "application/json":
            raise ValueError("Send this request as application/json.")
        raw_length = self.headers.get("Content-Length")
        if raw_length is None or not raw_length.isdecimal():
            raise ValueError("A valid Content-Length header is required.")
        length = int(raw_length)
        if length > 2_000_000:
            raise RequestTooLarge
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("The JSON request body must be an object.")
        return payload

    def do_GET(self) -> None:
        if not self._local_host():
            self.send_error(403)
            return
        path = urlparse(self.path).path
        if path == "/" or path == "/index.html":
            page = Path(__file__).with_name("ui.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.end_headers()
            self.wfile.write(page)
            return
        if path == "/api/jobs":
            with MANAGER.lock:
                jobs = sorted(MANAGER.jobs.values(), key=lambda j: j["created_at"], reverse=True)
                self._json([MANAGER.public(j) for j in jobs])
            return
        if path == "/api/youtube/status":
            try:
                from .youtube import status
                self._json(status())
            except Exception as exc:
                LOG.exception("Could not read YouTube connection status")
                self._json({"connected": False, "error": "YouTube connection status is unavailable."}, 503)
            return
        if path.startswith("/files/"):
            parts = [unquote(x) for x in path.split("/")[2:]]
            if len(parts) < 2 or not re.fullmatch(r"[a-f0-9]{12}", parts[0]):
                self.send_error(404)
                return
            target = (JOB_ROOT / parts[0]).joinpath(*parts[1:]).resolve()
            if not target.is_relative_to(JOB_ROOT.resolve()) or not target.is_file():
                self.send_error(404)
                return
            total = target.stat().st_size
            range_header = self.headers.get("Range")
            start, end, status = 0, total - 1, 200
            if range_header:
                match = re.fullmatch(r"bytes=(\d*)-(\d*)", range_header.strip())
                if not match:
                    self.send_error(416)
                    return
                left, right = match.groups()
                if left:
                    start = int(left)
                    end = min(int(right), total - 1) if right else total - 1
                elif right:
                    start = max(0, total - int(right))
                if start > end or start >= total:
                    self.send_error(416)
                    return
                status = 206
            length = end - start + 1
            self.send_response(status)
            self.send_header("Content-Type", mimetypes.guess_type(target.name)[0] or "application/octet-stream")
            self.send_header("Content-Length", str(length))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Cache-Control", "no-store")
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
            self.send_header("Content-Disposition", f'inline; filename="{target.name}"')
            self.end_headers()
            with target.open("rb") as file:
                file.seek(start)
                remaining = length
                while remaining:
                    chunk = file.read(min(128 * 1024, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
            return
        self.send_error(404)

    def do_POST(self) -> None:
        if not self._local_host() or not self._origin_allowed():
            self.send_error(403)
            return
        path = urlparse(self.path).path
        try:
            body = self._body()
            if path == "/api/youtube/connect":
                try:
                    from .youtube import connect
                    self._json(connect(), 200)
                except Exception as exc:
                    LOG.exception("YouTube connection failed")
                    self._json({"error": "YouTube connection failed. Check the dashboard log for details."}, 503)
                return
            if path == "/api/youtube/disconnect":
                from .youtube import disconnect
                disconnect()
                self._json({"connected": False})
                return
            category_match = re.fullmatch(r"/api/jobs/([a-f0-9]{12})/category", path)
            if category_match:
                try:
                    job = MANAGER.confirm_category(
                        category_match.group(1), str(body.get("category", "")),
                        str(body.get("layout", "")),
                    )
                except ValueError as exc:
                    self._json({"error": str(exc)}, 409)
                    return
                if not job:
                    self._json({"error": "Video job not found."}, 404)
                    return
                self._json(job, 202)
                return
            upload_match = re.fullmatch(r"/api/jobs/([a-f0-9]{12})/clips/(\d+)/upload", path)
            if upload_match:
                job_id, rank_text = upload_match.groups()
                rank = int(rank_text)
                with MANAGER.lock:
                    job = MANAGER.jobs.get(job_id)
                    candidate = next((c for c in job.get("candidates", [])
                                      if int(c.get("rank", 0)) == rank), None) if job else None
                    if not candidate or candidate.get("render_status") != "ready":
                        self._json({"error": "Rendered clip not found."}, 404)
                        return
                    if candidate.get("youtube_video_id"):
                        self._json({"error": "This short has already been uploaded."}, 409)
                        return
                    package = dict(candidate.get("packaging", {}))
                    from .metadata_quality import title_is_generic
                    if title_is_generic(package.get("title", "")):
                        self._json({
                            "error": "Add a specific title for the actual gameplay moment before uploading."
                        }, 400)
                        return
                    clip_path = JOB_ROOT / job_id / "clips" / f"clip_{rank:02d}.mp4"
                    thumbnail_index = int(package.get("thumbnail_index", 0))
                    thumbnail_path = JOB_ROOT / job_id / "thumbnails" / f"clip_{rank:02d}" / f"thumbnail_{thumbnail_index + 1}.jpg"
                try:
                    from .youtube import upload
                    result = upload(clip_path, package)
                except Exception as exc:
                    LOG.exception("YouTube upload failed for %s rank %s", job_id, rank)
                    self._json({"error": "YouTube upload failed. Check the dashboard log for details."}, 502)
                    return
                with MANAGER.lock:
                    candidate["youtube_video_id"] = result["video_id"]
                    candidate["youtube_video_url"] = result["url"]
                    candidate["youtube_privacy"] = result["privacy_status"]
                    if thumbnail_path.is_file():
                        candidate["youtube_thumbnail_status"] = "processing"
                    MANAGER.update(job_id, candidates=job["candidates"])
                if thumbnail_path.is_file():
                    threading.Thread(
                        target=_apply_uploaded_thumbnail,
                        args=(job_id, rank, result["video_id"], thumbnail_path),
                        name=f"youtube-thumbnail-{rank}", daemon=True,
                    ).start()
                    result["thumbnail_status"] = "processing"
                self._json(result, 201)
                return
            if path == "/api/jobs":
                source = str(body.get("source", "")).strip()
                top = int(body.get("top", 10))
                if not source:
                    self._json({"error": "Paste a YouTube URL or local video path."}, 400)
                    return
                if not (source.startswith(("https://", "http://")) or Path(source).expanduser().exists()):
                    self._json({"error": "That URL or local video file could not be found."}, 400)
                    return
                if not source.startswith(("https://", "http://")):
                    source = str(Path(source).expanduser().resolve())
                if not 1 <= top <= 30:
                    self._json({"error": "Choose between 1 and 30 candidate clips."}, 400)
                    return
                self._json(MANAGER.create(source, top), 201)
                return
            retry_match = re.fullmatch(r"/api/jobs/([a-f0-9]{12})/retry", path)
            if retry_match:
                try:
                    with MANAGER.lock:
                        current = MANAGER.jobs.get(retry_match.group(1))
                        failure_stage = current.get("failure_stage") if current else None
                    job = (MANAGER.retry_render(retry_match.group(1)) if failure_stage == "render"
                           else MANAGER.retry_analysis(retry_match.group(1)))
                except ValueError as exc:
                    self._json({"error": str(exc)}, 409)
                    return
                if not job:
                    self._json({"error": "Video job not found."}, 404)
                    return
                self._json(job, 202)
                return
            refresh_package_match = re.fullmatch(
                r"/api/jobs/([a-f0-9]{12})/clips/(\d+)/packaging/refresh", path
            )
            if refresh_package_match:
                job_id, rank_text = refresh_package_match.groups()
                rank = int(rank_text)
                field = str(body.get("field", "all"))
                if field not in {"all", "title", "thumbnail_text", "caption", "description", "tags"}:
                    self._json({"error": "Choose title, thumbnail text, caption, description, tags, or all."}, 400)
                    return
                with MANAGER.lock:
                    job = MANAGER.jobs.get(job_id)
                    candidate = next((c for c in job.get("candidates", [])
                                      if int(c.get("rank", 0)) == rank), None) if job else None
                    if not candidate or candidate.get("render_status") not in {"ready", "planned"}:
                        self._json({"error": "Planned or rendered Short not found."}, 404)
                        return
                    candidate_snapshot = json.loads(json.dumps(candidate))
                    package = candidate.get("packaging", {})
                    previous = package if field == "all" else (
                        {"title": package.get("title"), "thumbnail_text": package.get("thumbnail_text")}
                        if field == "title" else (
                            {"current_title": package.get("title"),
                             "previous_thumbnail_text": package.get("thumbnail_text")}
                            if field == "thumbnail_text" else package.get(field)
                        )
                    )
                try:
                    from .metadata import generate_metadata
                    generated = generate_metadata(candidate_snapshot, field, previous)
                except Exception as exc:
                    LOG.warning("Upload copy refresh failed for %s rank %s (%s): %s",
                                job_id, rank, field, exc)
                    self._json({"error": f"Could not generate {field} copy: {exc}"}, 502)
                    return

                with MANAGER.lock:
                    job = MANAGER.jobs.get(job_id)
                    candidate = next((c for c in job.get("candidates", [])
                                      if int(c.get("rank", 0)) == rank), None) if job else None
                    if not candidate or candidate.get("render_status") not in {"ready", "planned"}:
                        self._json({"error": "Planned or rendered Short is no longer available."}, 404)
                        return
                    package = candidate.setdefault("packaging", {})
                    package.update(generated)
                    manual_fields = set(package.get("manual_fields", [])) - set(generated)
                    if manual_fields:
                        package["manual_fields"] = sorted(manual_fields)
                    else:
                        package.pop("manual_fields", None)
                    package["ai_generated"] = True
                    package.pop("generation_note", None)
                    if candidate.get("render_status") == "ready" and ("title" in generated or "thumbnail_text" in generated):
                        try:
                            from .packaging import create_thumbnails
                            clip_path = JOB_ROOT / job_id / "clips" / f"clip_{rank:02d}.mp4"
                            thumb_dir = JOB_ROOT / job_id / "thumbnails" / f"clip_{rank:02d}"
                            thumb_paths = create_thumbnails(
                                clip_path, thumb_dir, package["title"], package.get("thumbnail_text")
                            )
                            if thumb_paths:
                                version = time.time_ns()
                                package["thumbnails"] = [
                                    f"/files/{job_id}/thumbnails/clip_{rank:02d}/{Path(p).name}?v={version}"
                                    for p in thumb_paths
                                ]
                                package["thumbnail_index"] = min(
                                    int(package.get("thumbnail_index", 0)), len(thumb_paths) - 1
                                )
                        except Exception as exc:
                            LOG.warning("Could not refresh thumbnail options for %s rank %s: %s",
                                        job_id, rank, exc)
                    MANAGER.update(job_id, candidates=job["candidates"])
                    self._json(package)
                return
            plan_match = re.fullmatch(r"/api/jobs/([a-f0-9]{12})/plan", path)
            if plan_match:
                job_id = plan_match.group(1)
                ranks = sorted({int(x) for x in body.get("ranks", [])})
                with MANAGER.lock:
                    job = MANAGER.jobs.get(job_id)
                    allowed = {int(c["rank"]) for c in job["candidates"]} if job else set()
                if not job:
                    self._json({"error": "Video job not found."}, 404)
                    return
                ranks = [rank for rank in ranks if rank in allowed]
                if not ranks:
                    self._json({"error": "Select at least one candidate to plan."}, 400)
                    return
                requested_layout = str(body.get("layout") or (job.get("content_profile") or {}).get("layout", "full_frame"))
                category = (job.get("content_profile") or {}).get("category", "unknown")
                if requested_layout not in LAYOUTS or (category != "gaming" and requested_layout == "gameplay_split"):
                    self._json({"error": "That layout is not available for the confirmed content category."}, 400)
                    return
                job.setdefault("content_profile", {})["layout"] = requested_layout
                cam_rect = str(body.get("cam_rect", "auto"))
                game_rect = str(body.get("game_rect", "")).strip() or None
                for candidate in job["candidates"]:
                    if int(candidate["rank"]) in ranks:
                        candidate["render_status"] = "planning"
                        candidate["selected"] = True
                MANAGER.update(job_id, candidates=job["candidates"], status="planning", phase="planning",
                               message=f"Planning {len(ranks)} selected Short(s) before rendering.")
                MANAGER.plan(job_id, ranks, cam_rect, game_rect)
                self._json({"ok": True, "message": "Pre-render plan queued."}, 202)
                return
            package_match = re.fullmatch(r"/api/jobs/([a-f0-9]{12})/clips/(\d+)/packaging", path)
            if package_match:
                job_id, rank_text = package_match.groups()
                rank = int(rank_text)
                with MANAGER.lock:
                    job = MANAGER.jobs.get(job_id)
                    candidate = next((c for c in job.get("candidates", [])
                                      if int(c.get("rank", 0)) == rank), None) if job else None
                    if not candidate or candidate.get("render_status") not in {"ready", "planned"}:
                        self._json({"error": "Planned or rendered Short not found."}, 404)
                        return
                    package = candidate.setdefault("packaging", {})
                    manual_fields = set(package.get("manual_fields", []))
                    thumbnail_text_changed = (
                        "thumbnail_text" in body
                        and str(body["thumbnail_text"]) != str(package.get("thumbnail_text", ""))
                    )
                    if "privacy_status" in body:
                        privacy_status = str(body["privacy_status"]).lower()
                        if privacy_status not in {"public", "private", "unlisted"}:
                            self._json({"error": "Choose Public, Private, or Unlisted."}, 400)
                            return
                        package["privacy_status"] = privacy_status
                    for key, limit in (("title", 100), ("thumbnail_text", 60),
                                       ("caption", 500), ("description", 5000)):
                        if key in body:
                            value = str(body[key])[:limit]
                            if key == "thumbnail_text":
                                value = " ".join(value.split()[:3])
                            package[key] = value
                            manual_fields.add(key)
                    if thumbnail_text_changed and candidate.get("render_status") == "ready":
                        try:
                            from .packaging import create_thumbnails
                            clip_path = JOB_ROOT / job_id / "clips" / f"clip_{rank:02d}.mp4"
                            thumb_dir = JOB_ROOT / job_id / "thumbnails" / f"clip_{rank:02d}"
                            thumb_paths = create_thumbnails(
                                clip_path, thumb_dir, package.get("title", ""), package["thumbnail_text"]
                            )
                            if thumb_paths:
                                version = time.time_ns()
                                package["thumbnails"] = [
                                    f"/files/{job_id}/thumbnails/clip_{rank:02d}/{Path(p).name}?v={version}"
                                    for p in thumb_paths
                                ]
                        except Exception as exc:
                            LOG.warning("Could not rebuild thumbnails for %s rank %s: %s", job_id, rank, exc)
                    if "tags" in body:
                        package["tags"] = [str(tag)[:100] for tag in body["tags"][:30]
                                           if str(tag).strip()]
                        manual_fields.add("tags")
                    if manual_fields:
                        package["manual_fields"] = sorted(manual_fields)
                    if "thumbnail_index" in body:
                        index = int(body["thumbnail_index"])
                        if 0 <= index < len(package.get("thumbnails", [])):
                            package["thumbnail_index"] = index
                    MANAGER.update(job_id, candidates=job["candidates"])
                    self._json(package)
                return
            match = re.fullmatch(r"/api/jobs/([a-f0-9]{12})/render", path)
            control_match = re.fullmatch(r"/api/jobs/([a-f0-9]{12})/(pause|resume)", path)
            if control_match:
                job_id, action = control_match.groups()
                try:
                    job = MANAGER.request_pause(job_id) if action == "pause" else MANAGER.request_resume(job_id)
                except ValueError as exc:
                    self._json({"error": str(exc)}, 409)
                    return
                if not job:
                    self._json({"error": "Video job not found."}, 404)
                    return
                self._json(job, 202)
                return
            if match:
                job_id = match.group(1)
                ranks = sorted({int(x) for x in body.get("ranks", [])})
                with MANAGER.lock:
                    job = MANAGER.jobs.get(job_id)
                    allowed = {int(c["rank"]) for c in job["candidates"]} if job else set()
                if not job:
                    self._json({"error": "Video job not found."}, 404)
                    return
                ranks = [rank for rank in ranks if rank in allowed]
                if not ranks:
                    self._json({"error": "Select at least one candidate to render."}, 400)
                    return
                with MANAGER.lock:
                    missing_plans = [rank for rank in ranks
                                     if not next(c for c in job["candidates"]
                                                 if int(c["rank"]) == rank).get("edit_plan", {}).get("status") == "ready"]
                if missing_plans:
                    self._json({"error": f"Plan and review Short(s) {', '.join(map(str, missing_plans))} before rendering."}, 409)
                    return
                cam_rect = str(body.get("cam_rect", "auto"))
                game_rect = str(body.get("game_rect", "")).strip() or None
                for candidate in job["candidates"]:
                    if int(candidate["rank"]) in ranks:
                        candidate["render_status"] = "queued"
                        candidate["selected"] = True
                MANAGER.update(job_id, candidates=job["candidates"], status="queued", phase="render",
                               pending_render={"ranks": ranks, "cam_rect": cam_rect, "game_rect": game_rect},
                               message=f"Queued {len(ranks)} short(s) for rendering.")
                MANAGER.render(job_id, ranks, cam_rect, game_rect)
                self._json({"ok": True, "message": "Render queued."}, 202)
                return
            self.send_error(404)
        except RequestTooLarge:
            self._json({"error": "Request body exceeds the 2 MB limit."}, 413)
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self._json({"error": f"Invalid request: {exc}"}, 400)


class RequestTooLarge(Exception):
    """Raised before reading an oversized dashboard request body."""


def serve(host: str = "127.0.0.1", port: int = 8765) -> None:
    try:
        parsed_host = ipaddress.ip_address(host.strip("[]"))
        loopback = parsed_host.is_loopback
    except ValueError:
        loopback = host.lower().rstrip(".") == "localhost"
    if not loopback:
        raise ValueError("The dashboard only accepts loopback hosts (127.0.0.1, ::1, or localhost).")
    server = ThreadingHTTPServer((host, port), Handler)
    MANAGER.recover_interrupted()
    LOG.info("Dashboard ready at http://%s:%d", host, port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        LOG.info("Dashboard stopped")
    finally:
        server.server_close()
        MANAGER.pool.shutdown(wait=False, cancel_futures=True)

