# Shorts Studio

Shorts Studio is a local dashboard for finding moments in long videos and turning the moments you choose into vertical Shorts. It supports gaming, comedy, reactions, interviews, tutorials, sports, vlogs, and other formats.

The app analyzes a source, suggests moments, helps you plan the hook and ending, renders a captioned 1080 × 1920 video, and prepares editable upload copy. You review and select the clips. It does not upload anything until you click **Upload to YouTube**.

## What you need

- Windows, macOS, or Linux.
- Python 3.12 recommended.
- FFmpeg and FFprobe.
- Internet access for installing packages, downloading YouTube sources, and fetching speech or vision models on first use.
- For YouTube URL downloads, Node.js 22+ or Deno 2.3+ is recommended. Without a supported JavaScript runtime, some YouTube videos may fail to download. Local video files do not need yt-dlp or this runtime.
- Optional: a Groq API key for visual category suggestions, AI candidate review, and AI-generated upload copy.
- Optional: a Google OAuth Desktop app client for uploading directly to YouTube.

Speech recognition and rendering run on your computer. The selected Whisper model downloads the first time it is used. GPU acceleration is optional; the app falls back to CPU if CUDA is unavailable.

## Step 1: Download the project

Open Terminal, PowerShell, or Command Prompt and run:

```bash
git clone https://github.com/3000sagar/shorts-studio.git
cd shorts-studio
```

If you already downloaded the repository, open a terminal in the folder containing `requirements.txt` instead.

## Step 2: Install system tools

### Windows PowerShell

Install Python 3.12, FFmpeg, and Node.js LTS:

```powershell
winget install Python.Python.3.12
winget install Gyan.FFmpeg
winget install OpenJS.NodeJS.LTS
```

Close and reopen PowerShell, then check the installations:

```powershell
py -3.12 --version
ffmpeg -version
ffprobe -version
node --version
```

Node.js should report version 22 or newer. Deno 2.3+ is an alternative; see [Deno's installation page](https://docs.deno.com/runtime/getting_started/installation/).

### macOS

With [Homebrew](https://brew.sh/), install Python, FFmpeg, and Node.js:

```bash
brew install python@3.12 ffmpeg node
python3.12 --version
ffmpeg -version
ffprobe -version
node --version
```

Node.js should report version 22 or newer. Deno 2.3+ is also supported.

### Debian or Ubuntu Linux

Install Python, FFmpeg, and the Python virtual environment package:

```bash
sudo apt update
sudo apt install -y python3.12 python3.12-venv ffmpeg
python3.12 --version
ffmpeg -version
ffprobe -version
```

Install Node.js 22+ using the [official Node.js instructions](https://nodejs.org/en/download) or install Deno 2.3+ from [Deno's installation page](https://docs.deno.com/runtime/getting_started/installation/). Confirm it is available with `node --version` or `deno --version`.

On other Linux distributions, install Python 3.12, FFmpeg/FFprobe, and one supported JavaScript runtime with that distribution's package manager or the official installation instructions above.

## Step 3: Create a Python environment and install dependencies

Use a virtual environment so the project's packages stay separate from system Python.

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### macOS or Linux

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

The dependency file includes yt-dlp and its YouTube challenge solver. If installation fails, check that the virtual environment is active or run pip through the `.venv` Python shown above.

## Step 4: (Optional) Configure AI features

The basic pipeline works without a Groq API key. Without one, choose the category and layout yourself; the app still ranks candidates from available signals and creates basic transcript-based upload copy. AI candidate reviews, automatic visual category suggestions, and refreshing AI copy fields require a key.

To enable those features, create a `.env` file in the project folder next to `config.yaml`:

```dotenv
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-120b
# Optional. If omitted, the app uses its default vision model.
GROQ_VISION_MODEL=qwen/qwen3.8-27b
```

Keep the real key private. Do not share it in screenshots, issues, or public posts, and do not commit `.env`. When Groq features are enabled, sampled frame sheets and transcript or candidate text may be sent to Groq for analysis or copy suggestions. The source video and rendered files remain on your computer unless you upload a Short.

## Step 5: Start the dashboard

Run the command from the project folder.

### Windows PowerShell

```powershell
.\.venv\Scripts\python.exe -m shorts ui --host 127.0.0.1 --port 8765
```

### macOS or Linux

```bash
.venv/bin/python -m shorts ui --host 127.0.0.1 --port 8765
```

Keep the terminal open while you use the app. Open <http://127.0.0.1:8765> in your browser. Press `Ctrl+C` in the terminal to stop the dashboard.

On Windows, you can also double-click `start_dashboard.bat`. It uses `.venv` or `venv` when present, and falls back to the system `python` command otherwise.

The dashboard accepts loopback addresses only (`127.0.0.1`, `::1`, or `localhost`). It rejects non-local Host headers and cross-origin state-changing requests. It is designed for your own computer, not exposure to a LAN or the public internet.

## Step 6: Make a Short

1. Paste a YouTube URL or enter the full path to a local video file. Choose how many candidate moments to find, then click **Analyze & find moments**.
2. Wait while the app downloads or reuses the source and samples frames. Review the suggested category and layout. Confirm or change them before full analysis starts. Without Groq vision, select the category and layout yourself.
3. Wait for speech transcription, audio and visual analysis, ranking, and previews. Replay heatmaps and live chat are extra signals; some sources do not provide them.
4. Review candidate previews, transcripts, scores, and explanations. Scores help rank moments from available evidence; they are not view forecasts. Select the moments you want to turn into Shorts.
5. Click **Plan selected**. Review the hook, ending, pacing notes, and framing for each selected moment. Change the layout if needed and plan again to preview the change.
6. Click **Render planned**. The app renders only selected, planned clips as 1080 × 1920 vertical videos with timed captions, then checks the output file.
7. Watch the rendered preview. Edit the title, thumbnail words, caption, description, tags, and visibility. Refresh individual copy fields when Groq is configured. Three thumbnail options are provided when available.
8. Download the MP4, or connect YouTube and click **Upload to YouTube**. Choose Public, Private, or Unlisted for each clip. Uploading is a separate, explicit action.

### How the layouts work

- **Gaming with a detected facecam:** gameplay appears above and the gamer below. Facecam detection can find a camera in different parts of the source frame.
- **Gaming without a detected facecam:** the app keeps the full source frame over a blurred background.
- **Stand-up, talking head, or vlog:** the app uses a portrait crop when it finds a stable face; otherwise, it keeps the complete source frame over a blurred background.
- **Reaction, podcast, tutorial, sports, animation, and other formats:** confirm the suggested category and choose an available layout that preserves the important context.

The category suggestion is based on sampled frames, not a full visual understanding of every second. Review the category, framing, and rendered preview before publishing. AI suggestions and scores cannot guarantee views or reach.

## Step 7: (Optional) Enable YouTube uploads

You can use the app without connecting YouTube. To upload from the dashboard:

1. In [Google Cloud Console](https://console.cloud.google.com/), create or select a project and enable **YouTube Data API v3**.
2. Configure the OAuth consent screen. While it is in Testing mode, add your Google account as a test user.
3. Create an OAuth client ID with type **Desktop app** and download its JSON file.
4. Place the file in the project folder and name it exactly `client_secret.json`.
5. Start the dashboard, click **Connect YouTube**, and complete Google sign-in.
6. Check the connected channel name in the dashboard before uploading.

The app stores its OAuth token at `out/youtube_token.json`. Do not share or commit `client_secret.json` or the token. If your Google account manages multiple channels, note that the app currently uses the first channel returned by Google's API; it does not have a channel picker.

## Where files are saved

Dashboard jobs, downloaded sources, analysis artifacts, previews, rendered Shorts, and thumbnail options are stored under `out/jobs/`. Reusable source downloads and analysis caches are stored under `cache/`. Keep a backup of any outputs you want to preserve. These folders can contain large video files.

## Command-line use (optional)

Find and rank moments without opening the dashboard:

```bash
python -m shorts pick "https://www.youtube.com/watch?v=VIDEO_ID"
python -m shorts pick "/path/to/video.mp4" --top 10
```

Add `--render` to render the current top candidates:

```bash
python -m shorts pick "/path/to/video.mp4" --top 5 --render
```

Use `python -m shorts --help` and `python -m shorts pick --help` to see available options. On Windows, replace `python` with `.\.venv\Scripts\python.exe`; on macOS or Linux, use `.venv/bin/python`.

## Settings

- `config.yaml` controls ranking signals, clip boundaries, candidate counts, and output preferences.
- `WHISPER_MODEL` and `WHISPER_DEVICE` control full-source transcription. Defaults: `small` and `auto`.
- `CAPTION_WHISPER_MODEL` and `CAPTION_WHISPER_DEVICE` control caption transcription. Defaults: `large-v3` and `auto`.
- Set the device to `cuda` to request CUDA, `cpu` to use the processor, or `auto` to let the app choose.
- On Windows, the app looks for CUDA 12 and cuDNN 9 DLLs in standard NVIDIA Toolkit folders and `Downloads\cuBLAS.and.cuDNN_CUDA12*`. For a custom location, set `CUDA_RUNTIME_DLL_DIR` or place the DLLs in the project `cuda-runtime` folder. CPU mode remains available if CUDA cannot be loaded.

## Troubleshooting

- **`python` or `ffmpeg` is not found:** close and reopen the terminal after installation. Check `py -3.12 --version` (Windows) or `python3.12 --version` (macOS/Linux), plus `ffmpeg -version` and `ffprobe -version`.
- **YouTube URL download returns HTTP 403:** update the project dependencies with `.venv`'s Python and check that Node.js 22+ or Deno 2.3+ is installed. YouTube may still restrict a video by region, age, account access, or its current download formats.
- **The dashboard shows 404 for YouTube routes or requests a restart:** stop the dashboard with `Ctrl+C`, reopen it from the project folder using the `.venv` Python command above, then reload the browser page.
- **Google says the app is blocked:** add the account as a test user on the OAuth consent screen while the app is in Testing mode.
- **YouTube channel or upload is wrong:** check the connected channel name and per-video visibility before clicking upload. Multiple channels under one account are not selectable in the current version.
- **AI category suggestion, review, or copy refresh is unavailable:** check that `.env` is in the project root and contains a valid `GROQ_API_KEY`. Without the key, choose category and layout manually and use the basic transcript copy.
- **Transcription is slow or fails:** the first run downloads the selected speech model. Allow that download to finish, check disk space and memory, or set `CAPTION_WHISPER_MODEL` to a smaller supported model.
- **CUDA is unavailable:** continue on CPU or check that compatible CUDA 12 and cuDNN 9 libraries are installed and discoverable.

## Privacy and security

The dashboard listens on loopback only. It checks request Host and browser Origin headers, limits JSON request bodies to 2 MB, and sends browser security headers. It is intended for use on your own computer, not exposure to a LAN or the public internet. Source videos, jobs, model caches, OAuth tokens, and generated files are stored locally. Optional Groq features send selected frame sheets and transcript or candidate text to Groq. YouTube downloads and uploads communicate with YouTube/Google; a clip is uploaded only after you choose a visibility setting and click the upload button.

The repository ignores `.env` files, Google OAuth client and token files, private keys, local CUDA runtime folders, source caches, and generated outputs. Never commit API keys, `client_secret.json`, `out/youtube_token.json`, source videos, or generated private material.
