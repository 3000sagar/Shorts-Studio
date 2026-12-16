import json
import subprocess

import pytest

from shorts import download


def test_ytdlp_uses_installed_python_module_and_direct_http_formats(monkeypatch):
    monkeypatch.setattr(download.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(download.sys, "executable", "python-in-venv")

    assert download._ytdlp_command() == ["python-in-venv", "-m", "yt_dlp"]
    assert "protocol^=http" in download.YOUTUBE_FORMAT
    assert "protocol=m3u8" not in download.YOUTUBE_FORMAT


def test_http_403_download_failure_returns_actionable_error(tmp_path, monkeypatch):
    info = {"id": "abc123", "title": "Test", "formats": []}
    calls = iter([
        subprocess.CompletedProcess([], 0, stdout=json.dumps(info), stderr=""),
        subprocess.CompletedProcess([], 1, stdout="", stderr="HTTP Error 403: Forbidden"),
    ])
    monkeypatch.setattr(download, "_ytdlp_command", lambda: ["yt-dlp"])
    monkeypatch.setattr(download, "_youtube_runtime_args", lambda: [])
    monkeypatch.setattr(download.subprocess, "run", lambda *args, **kwargs: next(calls))

    with pytest.raises(download.DownloadError, match="YouTube rejected the selected stream"):
        download.download_video("https://youtu.be/abc123", tmp_path)
