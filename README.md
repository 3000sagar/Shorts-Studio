# Shorts Studio

Shorts Studio turns gameplay recordings and YouTube VODs into vertical, captioned YouTube Shorts. It analyzes a source video for promising moments, lets you review and select clips, renders only the clips you choose, and prepares editable upload metadata.

## What it does

- Accepts a YouTube video URL or a local video file.
- Looks for replay heatmap and live-chat signals when the YouTube source provides them.
- Analyzes audio, speech, and visual activity, then combines available signals to rank moments.
- Optionally re-ranks candidates with Groq AI.
- Shows candidate scores, explanations, and preview frames in a local dashboard.
- Renders selected clips as 1080 × 1920 vertical videos with word-timed captions.
- Builds three thumbnail options and editable English title, thumbnail phrase, caption, description, and tags. Without Groq, it creates basic transcript-based suggestions; with Groq, it generates and refreshes fields individually.
- Can connect to one YouTube channel through Google OAuth and upload clips with a per-video Public, Private, or Unlisted choice.
- Saves job state, caches, rendered clips, thumbnails, and the local YouTube token under `out/`.

AI-generated copy is based on the clip transcript. It is a suggestion, not a guarantee of views or reach.

## Requirements

- Python 3.12 is the recommended version. Python 3.10 or newer is required by the code, but dependency-wheel availability can vary by OS and Python version.
- FFmpeg **and** FFprobe available on `PATH`.
- Internet access to download YouTube sources, Python packages, and speech-recognition models.
- `yt-dlp` is installed from `requirements.txt` for YouTube URL downloads.
- A Groq API key is optional. Without it, basic signal ranking and transcript-based metadata remain available; AI re-ranking and AI metadata generation need the key.
- A Google OAuth Desktop app client is optional and only needed for YouTube upload.

Speech recognition runs locally with faster-whisper. The selected model downloads on first use; larger models take longer and use more memory. The default caption model is `large-v3`. Set `CAPTION_WHISPER_MODEL` to another faster-whisper model to change it. GPU/CUDA support is optional; automatic device selection falls back to CPU when CUDA is unavailable.

## Install

Use the commands for your operating system. Run them from the repository root (the folder containing `requirements.txt`).

### Windows PowerShell

Install Python 3.12 and FFmpeg. With [winget](https://learn.microsoft.com/windows/package-manager/winget/):

```powershell
winget install Python.Python.3.12
winget install Gyan.FFmpeg
```

Close and reopen PowerShell after installation, then check that Python, FFmpeg, and FFprobe are on `PATH`:

```powershell
py -3.12 --version
ffmpeg -version
ffprobe -version
```

Create an isolated environment and install the pinned Python dependencies:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, you can skip activation and call the virtual-environment Python directly:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### macOS

Install Python 3.12 and FFmpeg with Homebrew:

```bash
brew install python@3.12 ffmpeg
python3.12 --version
ffmpeg -version
ffprobe -version
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Debian or Ubuntu Linux

```bash
sudo apt update
sudo apt install -y python3.12 python3.12-venv ffmpeg
python3.12 --version
ffmpeg -version
ffprobe -version
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On other Linux distributions, install Python 3.12 and FFmpeg using that distribution's package manager, then use the same virtual-environment commands. Some systems may need their development/compiler tools to install Python packages if a compatible wheel is unavailable.

## Optional configuration

### Groq AI features

Create a `.env` file in the repository root (next to `config.yaml`) if you want AI re-ranking and AI-generated upload copy:

```dotenv
GROQ_API_KEY=your_groq_api_key
# Optional; defaults to openai/gpt-oss-120b
GROQ_MODEL=openai/gpt-oss-120b
```

Keep the real key private. Do not paste it into issues or commit `.env`. Without a key, the project still runs its audio, transcript, and visual pipeline, uses the available signals for ranking, and makes basic transcript-based packaging suggestions. Refreshing AI-generated fields requires the key.

### YouTube upload

YouTube upload is optional. To enable it:

1. In [Google Cloud Console](https://console.cloud.google.com/), create or choose a project and enable **YouTube Data API v3**.
2. Configure the OAuth consent screen. While the app is in Testing mode, add the Google account you will use as a test user.
3. Create an OAuth client ID of type **Desktop app** and download its JSON file.
4. Place that downloaded file at the repository root, named exactly `client_secret.json`.
5. Start the dashboard and select **Connect YouTube**. Sign in and choose the Google/YouTube account that owns the channel you intend to use.

The app requests YouTube upload and read-only YouTube channel scopes. Its OAuth token is saved at `out/youtube_token.json`, not in `.env`. Do not share or commit `client_secret.json` or the token. The repository `.gitignore` excludes both. If Google blocks sign-in during testing, check that the signed-in account is listed as a test user on the OAuth consent screen.

**Multiple channels under one Google account:** the current app does not provide a channel picker. It uses the first channel returned by Google's API for the signed-in account. If you manage multiple channels with the same Google login, verify the connected channel name in the dashboard before uploading. A channel picker is needed to select a different channel reliably.

## Run the dashboard

Start the server from the repository root:

```bash
python -m shorts ui
```

Then open <http://127.0.0.1:8765> in your browser. On Windows, you can also double-click `start_dashboard.bat`; it uses the project's `venv` if present, otherwise it uses the `python` found on `PATH`. If you created `.venv`, start with its interpreter explicitly:

```powershell
.\.venv\Scripts\python.exe -m shorts ui --host 127.0.0.1 --port 8765
```

```bash
.venv/bin/python -m shorts ui --host 127.0.0.1 --port 8765
```

Keep the terminal open while using the dashboard. Press `Ctrl+C` in that terminal to stop the server. By default, the dashboard binds to `127.0.0.1` so it is only available on your computer. Avoid binding to `0.0.0.0` on an untrusted network.

### Dashboard workflow

1. Paste a YouTube video URL or enter a local video path.
2. Choose how many candidate moments to find, then start analysis.
3. Let download, analysis, transcription, ranking, and previews finish. YouTube replay heatmaps and live chat are optional signals and may not exist for every source.
4. Review the candidates and select the moments you want.
5. Adjust facecam/gameplay regions if needed, then render the selected clips.
6. Review the video, captions, thumbnail choices, and editable upload fields. Use the refresh action on an individual field to generate a replacement when AI metadata is enabled.
7. Download the MP4, or connect YouTube, confirm the selected channel and visibility, and upload.

Jobs can be paused and resumed at safe checkpoints. A finished clip is reused when a render is retried. If the dashboard is closed during transcription, that transcription stage may need to run again; cached downloads and completed signal analysis are retained where possible.

## Command line

Find and rank moments without opening the dashboard:

```bash
python -m shorts pick "https://www.youtube.com/watch?v=VIDEO_ID"
python -m shorts pick "/path/to/gameplay.mp4" --top 10
```

Add `--render` to render the current top candidates:

```bash
python -m shorts pick "/path/to/gameplay.mp4" --top 5 --render
```

Evaluate ranking against the project's labels CSV:

```bash
python -m shorts eval --labels labels.csv
```

Use `python -m shorts --help`, `python -m shorts pick --help`, and `python -m shorts eval --help` for available options. On Windows without virtual-environment activation, replace `python` with `.\.venv\Scripts\python.exe` in these commands.

## Configuration and output

- `config.yaml` controls analysis signal weights, clip boundaries, candidate counts, and output preferences.
- `.env` holds optional local environment settings such as the Groq API key.
- `CAPTION_WHISPER_MODEL` changes the model used to transcribe each selected clip for captions (default: `large-v3`).
- `CAPTION_WHISPER_DEVICE` selects `auto`, `cpu`, or `cuda` for caption transcription (default: `auto`).
- `WHISPER_MODEL` and `WHISPER_DEVICE` control full-source transcription (defaults: `small` and `auto`).
- `out/jobs/` contains dashboard job state, downloaded sources, analysis artifacts, previews, rendered MP4s, and thumbnail options.
- `cache/` contains reusable source and analysis data.

These generated directories and credential files are ignored by Git. Back up any outputs you want to keep before deleting them.

## Video layout and limits

The final render is 1080 × 1920. The default automatic facecam crop assumes the camera overlay is in the lower-left area of the source; inspect the preview and adjust the crop controls for other layouts. The gameplay panel uses the source frame and can be adjusted separately. Rendering to 1080 × 1920 does not add detail missing from a low-resolution source.

YouTube replay heatmap and replay chat are not available for every source. First-time speech-model downloads and transcription can take several minutes or longer depending on the source length, hardware, and selected model. YouTube may also take time to process a newly uploaded video before its custom thumbnail can be applied.

## Troubleshooting

- **`ffmpeg` or `ffprobe` not found:** install FFmpeg, reopen the terminal, and verify both commands work.
- **YouTube download fails:** update the environment with `python -m pip install --upgrade yt-dlp`; some videos may also be unavailable to download.
- **Dashboard port is already in use:** stop the other Shorts Studio server with `Ctrl+C`, or choose another port, for example `python -m shorts ui --port 8766`.
- **YouTube endpoints return 404 or the page says routes were not loaded:** stop the old dashboard process and start the app again from this repository root using the virtual-environment Python. Reload the page afterward.
- **Google OAuth says access is blocked:** if the consent screen is in Testing mode, add the account as a test user in Google Cloud and reconnect.
- **YouTube authorization or upload fails:** confirm that YouTube Data API v3 is enabled, the signed-in account has a channel, and the connected channel shown in the dashboard is the intended one. With multiple channels on one Google account, see the limitation above.
- **AI packaging or refresh fails:** check that `.env` is in the repository root and contains a valid `GROQ_API_KEY`.
- **Caption transcription fails or is slow:** allow the initial model download to complete, check free disk space and memory, or set `CAPTION_WHISPER_MODEL` to a smaller supported faster-whisper model.
- **Requirements install fails:** use Python 3.12 in a fresh virtual environment and rerun the install command. Avoid installing into the global Python environment.

## Privacy and security

The dashboard is a local application. Source videos, job data, model caches, OAuth tokens, and generated files are stored locally unless you choose to connect an external service. YouTube downloads and uploads use YouTube/Google services; optional AI re-ranking and metadata generation send candidate/transcript text to Groq. Review Groq's current data practices before enabling those features.

Never commit `.env`, `client_secret.json`, `out/youtube_token.json`, source videos, or generated private material.
