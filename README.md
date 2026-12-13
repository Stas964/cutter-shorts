# Cutter Shorts

A pipeline that splits a long video into vertical short episodes (1080×1920) with
subtitles, a hook, music, and a cover on the first frame. Controlled from a FastAPI
web panel.

How it works: Parakeet transcribes the speech → the LLM picks episode boundaries and
the hook → ffmpeg cuts the clips and builds the vertical frame with background,
subtitles, and cover → the finished files land in `output/`.

---

## 1. Requirements

### Python

- **Python 3.10+** (tested on 3.11/3.12); `python` and `pip` must be on `PATH`.

Python dependencies (run from the project root):

```bash
pip install fastapi uvicorn[standard] jinja2 python-multipart openai pillow fuzzywuzzy
pip install -r requirements-parakeet.txt
```

`requirements-parakeet.txt` installs `onnx-asr[cpu,hub]`, the Parakeet speech
recognition engine. For faster fuzzy quote matching you can optionally install
`python-Levenshtein` (not required).

### ffmpeg and ffprobe (required, not Python)

Both binaries must be on `PATH` and come from the same build. The build needs:

| Component | Purpose |
|---|---|
| `libx264` | H.264 encoding (fallback when no hardware encoder is available) |
| `aac` | audio track |
| `ass` filter (libass) | burning in subtitles |
| `loudnorm`, `overlay`, `concat`, `scale`, `crop`, `fps` | frame and audio assembly |

Installation:

- **Windows:** a full build from https://www.gyan.dev/ffmpeg/builds/ (git-full) or
  `winget install Gyan.FFmpeg`; unzip it and add `bin` to `PATH`.
- **Linux:** `sudo apt install ffmpeg` (usually built with libass); fonts:
  `fonts-dejavu-core`.
- **macOS:** `brew install ffmpeg`.

Verification:

```bash
ffmpeg -version
ffprobe -version
ffmpeg -hide_banner -encoders | findstr libx264     # Linux/macOS: grep libx264
ffmpeg -hide_banner -filters  | findstr " ass "     # Linux/macOS: grep " ass "
```

If the `ass` filter is missing, subtitles will not render; you need a build with
libass.

A hardware encoder (`h264_nvenc` for NVIDIA, `h264_amf` for AMD) is optional.
If unsure, set `VIDEO_ENCODER=auto` or `libx264` in the settings.

### Font

A system TTF font is required: the cover looks for one in `C:/Windows/Fonts`,
`/usr/share/fonts/truetype/dejavu`, and `/usr/share/fonts/truetype/liberation`,
while libass resolves the font by name (`SUBS_FONT`, `Arial` by default).

- Windows: Arial is already installed.
- Linux: `sudo apt install fonts-dejavu-core` (or `fonts-liberation`), otherwise
  PIL falls back to its default font and the subtitles will look different.

### LLM server (required, external)

You need any OpenAI-compatible endpoint: LM Studio, Ollama (`/v1`), vLLM, or a
llama.cpp server. The project does not bundle or download a model. Configure:

- `LLM_BASE_URL` — for example `http://127.0.0.1:1234/v1`;
- `LLM_API_KEY` — any non-empty token if the server does not check it (e.g. `lm-studio`);
- `LLM_MODEL` — the name of the loaded model (often `local-model` in LM Studio).

The server must be reachable from the machine running the project.

### Internet access on the first STT run

The Parakeet TDT 0.6B v3 model (`int8`, ~0.6 GB) is downloaded automatically into
`models/parakeet-tdt-0.6b-v3` on the first transcription. After that, no internet is
needed. You can also place the model in that directory manually in advance.

### Disk space

At least ~3 GB: the STT model, render temp files, and finished episodes. More for
long source videos.

---

## 2. Directory structure

```
cutter_shorts/
├─ app.py                     # FastAPI app and pipeline
├─ run.py, start.bat          # launch scripts
├─ requirements-parakeet.txt  # Python dependencies for STT
├─ .env                       # settings (written by the web panel)
├─ core/                      # STT, LLM, rendering, cover, ffmpeg
├─ templates/                 # web interface
│
├─ uploads/                   # uploaded source videos        [created automatically]
├─ output/                    # results, one folder per run   [created automatically]
│  └─ _work/                  # render temp files             [created automatically]
│
├─ backgrounds/
│  ├─ attention/              # REQUIRED: at least one video for the hook
│  └─ media/                  # REQUIRED: at least one video for the main part
│
├─ music/                     # optional: music (disabled by default)
└─ models/
   └─ parakeet-tdt-0.6b-v3/   # STT model, downloaded automatically
```

### Required folders with content

- **`backgrounds/attention/`** — footage for the hook (the first seconds of an episode).
- **`backgrounds/media/`** — footage for the main part.

Each folder must contain **at least one** `.mp4/.mov/.mkv/.webm/.avi` file, otherwise
rendering stops with `No videos in ...`. The app does not create these folders, so make
them yourself. Files are picked at random, so you can put several there.

You can override the paths in `.env`: `ATTENTION_DIR`, `MEDIA_DIR`.

### Optional folders

- **`music/`** — tracks in `.mp3/.wav/.m4a/.aac/.flac/.ogg/.opus`. `MUSIC_VOLUME=0`
  by default, so no music is mixed in. Enable it in the settings; you can pin a specific
  file with `MUSIC_FILE`, otherwise a random track from `MUSIC_DIR` is used.
- **`models/`** — created when the model is downloaded; you can also populate it manually.

Create the folders manually:

```powershell
New-Item -ItemType Directory -Force uploads, output, backgrounds\attention, backgrounds\media, music, models
```

```bash
mkdir -p uploads output backgrounds/attention backgrounds/media music models
```

`uploads/`, `output/`, and `output/_work/` are created by the app on startup, but
`backgrounds/attention` and `backgrounds/media` are not.

---

## 3. Configuration and running

1. Install the Python dependencies and ffmpeg (see above).
2. Create the folders and put at least one video into `backgrounds/attention` and
   `backgrounds/media`.
3. Start the app:

   ```bash
   python run.py
   ```

   (or `start.bat`, or `python -m uvicorn app:app --reload --port 8000`)

4. Open http://127.0.0.1:8000 — `run.py` opens the browser automatically.
5. In the left column fill in `LLM_BASE_URL`, `LLM_API_KEY`, and `LLM_MODEL`, check
   `PARAKEET_MODEL_DIR`, and save — the values are written to `.env`.
6. Upload a video in the upload box and start processing.

Finished episodes appear in `output/<project_name>/`, along with `project.json`
(transcript cache, episode boundaries, cover title) and `cover_*.png`.

### Main `.env` parameters

All of them can be edited in the web panel. The key ones:

| Key | Default | Meaning |
|---|---|---|
| `CLIP_COUNT` | 4 | how many episodes to split into; lengths are derived automatically |
| `VOICE_SPEED` | 1.0 | speech speed-up factor |
| `HOOK_SEC` | 2.5 | hook length at the start of an episode |
| `HOOK_PAUSE` | 0.35 | pause after the hook |
| `HOOK_FIRST_CLIP` | true | whether to put a hook into the first episode |
| `WITH_SUBTITLES` | true | burn in subtitles |
| `SUBS_FONT` / `SUBS_FONT_SIZE` | Arial / 64 | font and size |
| `SUBS_MAX_WORDS_PER_LINE` | 4 | words per line (also for the hook) |
| `SUBS_OUTLINE` / `SUBS_SHADOW` | 4 / 2 | text outline and shadow |
| `SPLIT_SCREEN` / `SPLIT_RATIO` | false / 0.5 | original on top, background below |
| `MUSIC_VOLUME` | 0 | music volume (0 = disabled) |
| `VIDEO_ENCODER` | `h264_amf` | `auto`, `h264_nvenc`, `h264_amf`, `libx264`; use `auto` if unsure |
| `PARAKEET_MODEL_DIR` | models/parakeet-tdt-0.6b-v3 | where to download the model |
| `COVER_ENABLED` / `COVER_TITLE_LLM` | true / true | cover and LLM-generated title |

---

## 4. Common errors

| Message | Cause and fix |
|---|---|
| `ffmpeg not found in PATH` | install ffmpeg/ffprobe and restart the terminal |
| `Attention dir not found` / `Media dir not found` | create `backgrounds/attention` and `backgrounds/media` |
| `No videos in ...` | put at least one video into the corresponding folder |
| `No such filter: 'ass'` | ffmpeg build without libass — install a full build |
| `Connection error` / LLM timeout | LLM server is not running or `LLM_BASE_URL`/`LLM_MODEL` is wrong |
| STT hangs on the first file for a long time | the ~0.6 GB model is being downloaded; internet is required |
| Subtitles look different | the `SUBS_FONT` font is not installed on the system |
| Rendering fails on the encoder | set `VIDEO_ENCODER=libx264` |

---

## 5. Notes

- `output/`, `uploads/`, `backgrounds/`, `models/`, and media files are not meant for
  git — they are working data. Only the code is stored in the repository.
- The source video is never modified: all operations work on temp files in
  `output/_work/`.
- `DEBUG_MODE=true` reuses the project folder for the same video, so the transcript
  cache, episode boundaries, and cover title may persist between runs.

---

## 6. License

This project is distributed under the MIT License. Copyright (c) 2026 Stalker.
See [LICENSE](LICENSE) for the full text.
