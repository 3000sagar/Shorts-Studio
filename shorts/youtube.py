"""Local OAuth and resumable upload helpers for YouTube Shorts."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

ROOT = Path(__file__).resolve().parent.parent
CLIENT_FILE = ROOT / "client_secret.json"
TOKEN_FILE = ROOT / "out" / "youtube_token.json"
SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.readonly",
]


def _service():
    if not TOKEN_FILE.exists():
        return None
    credentials = Credentials.from_authorized_user_file(str(TOKEN_FILE), SCOPES)
    if credentials.expired and credentials.refresh_token:
        credentials.refresh(Request())
        TOKEN_FILE.write_text(credentials.to_json(), encoding="utf-8")
    if not credentials.valid:
        return None
    return build("youtube", "v3", credentials=credentials, cache_discovery=False)


def connect() -> dict[str, Any]:
    if not CLIENT_FILE.is_file():
        raise RuntimeError("client_secret.json was not found in the project folder.")
    flow = InstalledAppFlow.from_client_secrets_file(str(CLIENT_FILE), SCOPES)
    credentials = flow.run_local_server(
        host="127.0.0.1", port=0, open_browser=True, prompt="consent select_account",
        access_type="offline", include_granted_scopes="true",
    )
    service = build("youtube", "v3", credentials=credentials, cache_discovery=False)
    response = service.channels().list(part="snippet", mine=True, maxResults=50).execute()
    channels = response.get("items", [])
    if not channels:
        raise RuntimeError("Google authorization completed, but no YouTube channel was returned. Choose a channel account and try again.")
    TOKEN_FILE.parent.mkdir(parents=True, exist_ok=True)
    TOKEN_FILE.write_text(credentials.to_json(), encoding="utf-8")
    # The OAuth identity selects the channel context used by videos.insert.
    channel = channels[0]
    return {"connected": True, "channel_id": channel["id"],
            "channel_name": channel.get("snippet", {}).get("title", "YouTube channel")}


def status() -> dict[str, Any]:
    service = _service()
    if service is None:
        return {"connected": False}
    response = service.channels().list(part="snippet", mine=True, maxResults=50).execute()
    channels = response.get("items", [])
    if not channels:
        return {"connected": False}
    channel = channels[0]
    return {"connected": True, "channel_id": channel["id"],
            "channel_name": channel.get("snippet", {}).get("title", "YouTube channel")}


def disconnect() -> None:
    TOKEN_FILE.unlink(missing_ok=True)


def upload(clip_path: Path, package: dict[str, Any]) -> dict[str, str]:
    if not clip_path.is_file():
        raise RuntimeError("Rendered MP4 file was not found.")
    service = _service()
    if service is None:
        raise RuntimeError("Connect a YouTube channel before uploading.")
    title = str(package.get("title", "Gameplay short")).strip()[:100] or "Gameplay short"
    description = str(package.get("description", "")).strip()[:5000]
    caption = str(package.get("caption", "")).strip()
    if caption and caption not in description:
        description = f"{caption}\n\n{description}".strip()[:5000]
    tags = package.get("tags", [])
    if not isinstance(tags, list):
        tags = []
    privacy_status = str(package.get("privacy_status", "public")).lower()
    if privacy_status not in {"public", "private", "unlisted"}:
        raise RuntimeError("Choose Public, Private, or Unlisted before uploading.")
    # API's combined tag text limit is 500 characters.
    safe_tags: list[str] = []
    total = 0
    for tag in tags:
        value = str(tag).strip()[:100]
        if value and total + len(value) + (1 if safe_tags else 0) <= 500:
            safe_tags.append(value)
            total += len(value) + (1 if len(safe_tags) > 1 else 0)
    body = {
        "snippet": {"title": title, "description": description,
                    "tags": safe_tags, "categoryId": "20"},
        "status": {"privacyStatus": privacy_status},
    }
    media = MediaFileUpload(str(clip_path), mimetype="video/mp4", chunksize=8 * 1024 * 1024,
                            resumable=True)
    request = service.videos().insert(part="snippet,status", body=body, media_body=media)
    response = None
    while response is None:
        _, response = request.next_chunk()
    actual_privacy = response.get("status", {}).get("privacyStatus", privacy_status)
    return {"video_id": response["id"], "url": f"https://youtu.be/{response['id']}",
            "privacy_status": actual_privacy}


def set_thumbnail_when_ready(video_id: str, thumbnail_path: Path,
                             timeout_seconds: int = 900) -> None:
    """Wait for YouTube processing, then apply the selected Shorts thumbnail."""
    if not thumbnail_path.is_file():
        raise RuntimeError("Selected thumbnail image was not found on disk.")
    service = _service()
    if service is None:
        raise RuntimeError("YouTube connection expired before the thumbnail could be applied.")
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        response = service.videos().list(
            part="processingDetails", id=video_id,
        ).execute()
        items = response.get("items", [])
        if not items:
            raise RuntimeError("YouTube could not find the uploaded video while applying its thumbnail.")
        state = items[0].get("processingDetails", {}).get("processingStatus", "")
        if state == "succeeded":
            media = MediaFileUpload(str(thumbnail_path), mimetype="image/jpeg", resumable=False)
            service.thumbnails().set(videoId=video_id, media_body=media).execute()
            return
        if state == "failed":
            raise RuntimeError("YouTube video processing failed, so its custom thumbnail was not applied.")
        time.sleep(8)
    raise TimeoutError("YouTube is still processing this Short. The video uploaded; retry the thumbnail later in Studio.")
