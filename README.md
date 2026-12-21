# videocontext_mcp

**Let AI agents watch videos.** An [MCP](https://modelcontextprotocol.io) server that turns a video URL (YouTube, X/Twitter, Instagram, TikTok, or a public MP4) or a local video file into an agent-ready timeline: what is **on screen** (OCR, captions), what is **said** (platform subtitles or Whisper), and **timestamped keyframes** the agent can look at.

Everything runs locally. No API keys, no cloud calls besides downloading the video.

---

## Features

- **URLs or local files**: pass a link, or the absolute path of a video file (`mp4`, `mkv`, `mov`, `webm`, ...) or of a folder holding one. A `.srt`/`.vtt` with the same name next to the file replaces Whisper.
- **Just the part you need**: `start_sec` / `end_sec` analyze one stretch of a long video (cut without re-encoding, so a 12-min part of a 51-min podcast takes ~30 s on a T4); all times stay in source-video time.
- **Fits a token budget**: `token_budget` trims the reply (detail frames first, then contact sheets, long speech, every other scene) and reports what it dropped; the trimmed parts stay reachable through the other tools.
- **One merged timeline**: each scene carries its on-screen text and the speech heard while it was on screen.
- **Smart keyframes**: scene-cut detection + periodic sampling + final frame, deduplicated and ranked by change and text density. Long videos get proportionally more scenes.
- **Token-cheap images**: a timestamped **contact sheet** shows every scene (16 per image, ~800 tokens), plus a few large detail frames picked for faces/close-ups, readable text and sharpness. Black/fade frames are never sent.
- **Accurate on-screen text**: RapidOCR (PP-OCR) reads slides, charts, and code. Text recurring on most scenes (logos, watermarks, footers) is reported once instead of per scene.
- **Scene descriptions**: [Florence-2](https://huggingface.co/florence-community/Florence-2-base) captions every scene, so the agent knows what happens even when text is on screen.
- **Speech that skips the heavy work when it can**: uses the platform's own subtitles (manual or original-language ASR, never machine translations), and falls back to [faster-whisper](https://github.com/SYSTRAN/faster-whisper) with VAD and batched GPU decoding.
- **Robust language detection**: when audio language ID is unsure, the title, description, and OCR text break the tie.
- **Hallucination filtering**: drops non-speech / low-confidence / looping Whisper segments and reports transcript reliability.
- **Zoom in later**: `extract_video_frames` grabs sharp frames at any second, or a burst of evenly spaced frames across a short window (motion, animation, scrolling), reusing the cached download.
- **Recap for people**: `make_video_report` writes one minimal HTML page per video: chapters with a short summary, a collage of each chapter's scenes (click a frame for its on-screen text, description and speech, step through to the end), and the full transcript with minute timestamps. Print it from a browser for a PDF.
- **Long videos stay small**: past ~30 min of speech the transcript becomes chapters (platform chapters, or embedding-based topic segmentation) with verbatim key sentences picked by MMR, speaker labels (ECAPA x-vectors + spectral clustering, cut at word level) and key quotes: a 2.4 h podcast drops from ~39k to ~10k text tokens. `get_transcript_range` and `search_transcript` fetch the exact words on demand; with them an agent answered 30/30 test questions at ~1 call per question.
- **Fast scan**: long videos are scanned on a 240p copy; only the chosen scenes are read at 720p (2.4 h podcast: 712 s -> 280 s on a T4).
- **Fast repeats**: downloads are cached (TTL + size cap); analysis results are archived permanently, so repeat calls return instantly, even after the link dies.
- **Two transports**: `stdio` for desktop MCP clients, or HTTP (Streamable HTTP MCP at `/mcp` + a REST API).

## How it works

```
URL ──► yt-dlp (≤720p, cached) ──┬──► OpenCV scene detection ──► RapidOCR + Florence-2 ┐
                                 │                                                  ├──► timeline + keyframes
                                 └──► platform subtitles ─or─ faster-whisper ───────┘
```

Visual and audio analysis run in parallel, so total time is about the slower of the two.

### Architecture

```mermaid
flowchart TB
    client["MCP client / agent<br/>(Claude Desktop, Claude Code, ...)"]
    subgraph server["main.py: FastMCP server (stdio or HTTP) + FastAPI"]
        t1["analyze_video_url"]
        t2["get_transcript_range<br/>search_transcript"]
        t3["extract_video_frames"]
        t4["make_video_report"]
        rep["/reports static files"]
    end
    client -- "tool calls" --> server

    subgraph src["media_source.py"]
        ytdlp["yt-dlp download (≤720p)<br/>or local file"]
        clip["ffmpeg stream-copy clip<br/>(start_sec / end_sec)"]
        proxy["ffmpeg 240p scan proxy"]
        subs["platform subtitles"]
        cache[("media cache<br/>TTL + size cap")]
        archive[("result archive<br/>(JSON per URL)")]
    end

    subgraph pipe["video_pipeline.py: analyze_video()"]
        direction LR
        subgraph vis["visual thread"]
            scene["OpenCV scene detection<br/>+ periodic samples"]
            ocr["RapidOCR<br/>(screen text)"]
            cap["Florence-2-base<br/>(scene captions)"]
            pick["frame picking<br/>(YuNet faces, sharpness, text)"]
        end
        subgraph aud["audio (main thread)"]
            whisper["faster-whisper<br/>large-v3-turbo"]
            diar["condense.diarize<br/>ECAPA + spectral clustering"]
        end
        merge["timeline merge<br/>(adegan, ucapan, gambar)"]
    end

    subgraph cond["condense.py"]
        emb["multilingual-e5-small<br/>sentence embeddings"]
        chap["chapters + MMR digest<br/>(long videos)"]
        srch["hybrid search<br/>dense + keyword"]
    end

    t1 --> archive
    archive -- "miss" --> ytdlp --> cache
    ytdlp --> proxy --> scene --> ocr & cap & pick
    ytdlp -. range .-> clip --> scene & whisper
    ytdlp --> subs
    subs -- "found" --> merge
    subs -- "none" --> whisper --> diar --> merge
    ocr & cap & pick --> merge
    merge --> emb --> chap --> archive
    t2 --> archive
    t2 --> srch
    t3 --> cache
    t4 --> archive --> reportpy["report.py<br/>HTML recap"] --> rep
```

Stage results are cached (audio per URL, full result per URL and settings), so repeat calls and follow-up tools reuse the work instead of re-running the models.

## Requirements

- Python 3.10+ (developed on 3.12)
- [FFmpeg](https://ffmpeg.org/download.html) on `PATH` (yt-dlp needs it to merge video and audio)
- Optional: an NVIDIA GPU with CUDA 12. Works on CPU, but much slower.

### Hardware requirements

Measured on Google Colab (Intel Xeon 2.2 GHz, 6 cores / 12 threads, 52 GB RAM, NVIDIA L4) on an 8-minute and a 20-minute English video, with Whisper forced (no platform subtitles). CPU tiers pin the process to N threads to emulate a smaller CPU: that matches the core count, not a laptop's clock or thermals, so treat the times as a guide. RAM and VRAM are measured peaks.

| Tier | Hardware | Settings | Peak RAM | Peak VRAM | Time per 10 min of video | WER* |
|---|---|---|---|---|---|---|
| Fast | NVIDIA GPU, 6 GB+ VRAM | `WHISPER_MODEL=large-v3-turbo` | ~4.5 GB | ~4.5 GB | ~0.3-0.6 min | 6.6 % |
| Fast, low VRAM | NVIDIA GPU, 4-6 GB VRAM | + `WHISPER_COMPUTE_TYPE=int8_float16` | ~3.7 GB | ~4.0 GB | ~0.3-0.4 min | 6.6 % |
| Best CPU accuracy | 8 threads, 8 GB RAM | `WHISPER_MODEL=large-v3-turbo`, `WHISPER_CPU_THREADS=8`, `OCR_CPU_THREADS=8` | ~5.7 GB | - | ~3.5-4.5 min | 6.4 % |
| CPU balanced | 4 threads, 8 GB RAM | `WHISPER_MODEL=small`, threads = 4 | ~4.5 GB | - | ~3-4.5 min | 9.3 % |
| CPU fastest | 4 threads, 8 GB RAM | `WHISPER_MODEL=base`, threads = 4 | ~4.4 GB | - | ~2.5-3.7 min | 10.8 % |
| Minimum | 2 threads, 8 GB RAM | `WHISPER_MODEL=small`, threads = 2 | ~4.6 GB | - | ~5-6.5 min | 9.3 % |

\*Word error rate on a 20-minute talk against its manual subtitles. Music under the voice costs every tier about 17 %.

- 8 GB of RAM is enough; 16 GB is comfortable. 4 GB machines were not tested. CPU-only is 8-15x slower than a GPU; set `CUDA_VISIBLE_DEVICES=` to force CPU.
- On CPU, image captioning and Whisper share the cores, so more than ~4 physical cores helps little.
- With platform subtitles (default `USE_PLATFORM_SUBTITLES=1`) Whisper is skipped and most of the audio time disappears.
- The first call loads the models (~10 s, ~30 s from a cold disk) and the first run downloads the weights.

### Minimum and recommended hardware

Estimated from the tiers above. The machines named are examples of each class, not tested devices: a laptop CPU at 15-28 W runs slower than the pinned Xeon threads, so expect the upper end of each time range or a bit more.

| | Minimum | Recommended (CPU only) | Recommended (GPU) |
|---|---|---|---|
| CPU | 64-bit x86 or ARM, 2 cores / 4 threads (e.g. Intel Core i3-8130U, AMD Ryzen 3 3200U) | 4-8 cores (e.g. Intel Core i5-1135G7, AMD Ryzen 5 5600U, Apple M1) | any 4+ core CPU |
| RAM | 8 GB | 16 GB | 16 GB |
| GPU | none | none | NVIDIA with CUDA, 6 GB+ VRAM (e.g. RTX 3060, RTX 4060); 4 GB (GTX 1650) with `WHISPER_COMPUTE_TYPE=int8_float16` |
| Disk | 8 GB free, SSD preferred | 10 GB free SSD | 15 GB free SSD (the CUDA build of PyTorch alone is ~4.5 GB) |
| Settings | `WHISPER_MODEL=small`, threads = cores | `WHISPER_MODEL=large-v3-turbo`, threads = physical cores | defaults |
| Time per 10 min of video | ~5-7 min | ~3-4.5 min | ~0.3-0.6 min |

- Disk, measured on a CUDA install: Python packages 5.4 GB (PyTorch 4.4 GB; the CPU build is ~1 GB), model weights ~3 GB (Whisper large-v3-turbo ~1.6 GB, Florence-2-base ~0.5 GB, multilingual-e5-small ~0.5 GB, ECAPA and OCR <0.2 GB), and the download cache up to `MEDIA_CACHE_MAX_MB` (2 GB): ~11 GB in use, plus room for pip's download during install.
- Apple Silicon and AMD GPUs run on the CPU path: faster-whisper has no Metal or ROCm backend.
- Videos with platform subtitles skip Whisper, so even the minimum machine handles them in roughly the visual-scan time.

## Installation

```bash
git clone https://github.com/RasyaXDimas/videocontext_mcp.git
cd videocontext_mcp
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

# GPU only: install the CUDA build of PyTorch first (see https://pytorch.org/get-started/locally/)
pip install torch --index-url https://download.pytorch.org/whl/cu124

pip install -r requirements.txt
cp .env.example .env   # optional: tune settings
```

Models (Whisper, Florence-2, OCR, YuNet face detector) download automatically on first use.

## Usage

### With an MCP client (stdio)

**Claude Code**

```bash
claude mcp add videocontext -- /path/to/videocontext_mcp/.venv/bin/python /path/to/videocontext_mcp/main.py --mode stdio
```

**Claude Desktop** (`claude_desktop_config.json`)

```json
{
  "mcpServers": {
    "videocontext": {
      "command": "C:\\path\\to\\videocontext_mcp\\.venv\\Scripts\\python.exe",
      "args": ["C:\\path\\to\\videocontext_mcp\\main.py", "--mode", "stdio"]
    }
  }
}
```

Then just ask: *"Summarize this video: https://youtu.be/..."*

### As an HTTP server

```bash
python main.py --mode http --port 8000
# Windows shortcut (keeps model caches inside the project folder):
./start_server.ps1
```

| Endpoint | Description |
|---|---|
| `POST /mcp` | Streamable HTTP MCP endpoint |
| `POST /api/analyze` | Full analysis (JSON body mirrors the `analyze_video_url` tool) |
| `POST /api/frames` | Frames at given timestamps |
| `GET /health` | Device and model info |
| `GET /docs` | Interactive OpenAPI docs |

```bash
curl -X POST http://localhost:8000/api/analyze \
  -H "Content-Type: application/json" \
  -d '{"url": "https://www.youtube.com/watch?v=..."}'
```

## MCP tools

### `analyze_video_url`

| Argument | Default | Description |
|---|---|---|
| `url` | required | Video URL, or absolute path of a local video file (or of a folder holding one video) |
| `language` | auto | ISO-639-1 code (`"en"`, `"id"`, ...) to force the speech language |
| `task` | `transcribe` | `translate` = English transcript |
| `whisper_model` | from `.env` | e.g. `small`, `medium`, `turbo` |
| `scene_threshold` | `22.0` | Frame-difference threshold for scene cuts |
| `periodic_interval_sec` | `2.0` | Periodic sampling interval (catches gradual animations) |
| `max_keyframes` | `6` | Large detail frames (grows with video length); contact sheets come on top |
| `start_sec` / `end_sec` | whole video | Analyze only this stretch. The clip is cut without re-encoding, so it starts at the keyframe at or before `start_sec` (usually 0-5 s earlier; see `metadata.rentang`) |
| `token_budget` | none | Approximate token limit for the whole reply (text + images); see `anggaran_token` |
| `refresh` | `false` | Ignore the archive and re-analyze |

Returns a JSON summary followed by labelled keyframe images. Output keys are in Indonesian:

```jsonc
{
  "metadata": { "judul": "...", "uploader": "...", "durasi_detik": 312, "bab": [...], ... },
  "audio_info": { "sumber_transkrip": "whisper", "bahasa_terdeteksi": "en", "keandalan_transkrip": "tinggi", ... },
  "timeline": [
    { "waktu": "00:00", "detik": 0.0, "teks_layar": "Intro slide title", "ucapan": "[00:01] Hello everyone ..." },
    { "waktu": "00:14", "detik": 14.5, "deskripsi_visual": "a man standing in front of a whiteboard", "ucapan": "..." }
  ],
  "catatan_untuk_agent": ["...reliability hints for the agent..."],
  "waktu_proses_detik": { "total": 41.2, ... }
}
```

| Key | Meaning |
|---|---|
| `judul` / `deskripsi_sumber` / `bab` | title / description / chapters |
| `teks_layar` | on-screen text (OCR) |
| `deskripsi_visual` | Florence-2 scene description (omitted when the shot repeats) |
| `teks_tetap_di_layar` | text on most scenes (logo, watermark), listed once in `metadata` |
| `ucapan` | speech during the scene (short videos) |
| `bab` | long videos: chapters with `waktu`, `mulai`, `judul` (if the platform has chapters) and `inti` (verbatim key sentences, `[hh:mm:ss] S1: ...`) |
| `kutipan_kunci` | long videos: specific quotes across the whole video (sent last) |
| `pembicara` | in `audio_info` (long videos): share of talk time per diarized speaker |
| `keandalan_transkrip` | transcript reliability: `tinggi` (high), `sedang` (medium), `rendah` (low) |
| `catatan_untuk_agent` | notes telling the agent what to trust |
| `waktu_proses_detik` | processing time breakdown |
| `rentang` | in `metadata` when `start_sec`/`end_sec` was given: the analyzed stretch |
| `anggaran_token` | with `token_budget`: limit, estimated size and what was dropped |

### `extract_video_frames`

| Argument | Default | Description |
|---|---|---|
| `url` | required | Video URL or local file path |
| `timestamps` | | Up to 10 seconds, e.g. `[8.0, 9.5, 11.8]` |
| `start_sec` / `end_sec` / `count` | / / `6` | Without `timestamps`: a burst of `count` (2-10) evenly spaced frames across the window |
| `max_width` | `960` | Output JPEG width |

Use it to read chart numbers, code, or slides between the keyframes, or to follow motion frame by frame.

### Local files

In `stdio` mode the server runs as you, so any local video path works. In HTTP mode local paths are refused unless `LOCAL_VIDEO_DIRS` lists the folders allowed (anyone who can reach the port could otherwise read the server's disk). Chat clients do not pass an attached video file to MCP servers: give the agent the file's path instead (in Claude Code, drag the file into the terminal to paste its path).

### `make_video_report`

`make_video_report(url, chapters=None, refresh=False)` analyzes the video if needed and writes a self-contained HTML recap (`.cache/reports/<id>.html`, or `REPORT_DIR`; served at `/reports/<id>.html` in HTTP mode). Without `chapters` each chapter shows 2-3 verbatim key sentences (`REPORT_SUMMARY_TOKENS`, default 1500 in total); pass one `{"judul": ..., "ringkasan": ...}` per returned chapter to use titles and summaries the agent wrote. Each scene keeps a 480 px frame in the archive for this (`SCENE_THUMB_WIDTH`, 0 = off).

### `get_transcript_range` / `search_transcript`

For a video already analyzed: `get_transcript_range(url, start_sec, end_sec)` returns the verbatim lines of a time range (e.g. a chapter); `search_transcript(url, query, top_k=6)` returns the best-matching passages (multilingual embeddings plus a small keyword-overlap boost, `SEARCH_LEXICAL_WEIGHT`, default 0.1: exact names and numbers rank first). Long ranges are cut on a line and say which `start_sec` to call next.

## Configuration

All settings are optional; see [`.env.example`](.env.example) for the full list.

| Variable | Default | Description |
|---|---|---|
| `WHISPER_MODEL` | `small` | faster-whisper model (`small`, `medium`, `large-v3`, `turbo`, ...) |
| `WHISPER_COMPUTE_TYPE` / `WHISPER_CPU_THREADS` | `float16` (GPU), `int8` (CPU) / `0` (library default) | Whisper precision (`int8_float16` saves ~0.6 GB VRAM at the same WER) and CPU threads |
| `OCR_CPU_THREADS` | `6` | OCR threads on CPU |
| `WHISPER_BATCH_SIZE` | `16` (GPU) | Batched decoding; lower to `8` if VRAM is tight, `0` = sequential |
| `USE_PLATFORM_SUBTITLES` | `1` | Use platform subtitles when available and skip Whisper |
| `OCR_MIN_CONFIDENCE` | `0.7` | Drop OCR text below this confidence |
| `CAPTION_MODEL` / `CAPTION_TASK` | `florence-community/Florence-2-base` / `<DETAILED_CAPTION>` | Scene captioning |
| `CONTACT_SHEET` / `SHEET_FRAMES` / `SHEET_THUMB_WIDTH` | `1` / `16` / `256` | Contact sheet on/off, scenes per sheet, thumbnail width |
| `MAX_VIDEO_HEIGHT` | `720` | Download resolution cap |
| `MAX_SCENES` / `MAX_SCENES_CAP` | `16` / `60` | Scenes for short videos / upper bound for long ones |
| `MAX_BASE64_FRAMES` / `MAX_BASE64_FRAMES_CAP` | `6` / `10` | Large detail frames, same scaling |
| `CONDENSE` / `CONDENSE_MIN_TOKENS` / `CONDENSE_TOKENS` | `auto` / `6000` / `4000` | Chapter condensation: `auto` above the transcript size, `1` always, `0` never; token budget of the chapter text |
| `CONDENSE_EMBED_MODEL` | `intfloat/multilingual-e5-small` | Embeddings for chapters, MMR and search |
| `DIARIZE` / `DIARIZE_MODEL` / `DIARIZE_MIN_SEC` | `1` / `speechbrain/spkrec-ecapa-voxceleb` / `600` | Speaker labels in condensed transcripts; Whisper adds word times (to cut segments at speaker changes) for audio at least this long |
| `SCAN_PROXY_HEIGHT` / `SCAN_PROXY_MIN_SEC` | `240` / `300` | Scan videos at least this long on a low-res copy (`0` = off) |
| `SCAN_MODE` | `auto` | `auto`: proxy if available, else keyframes only for videos over 5 min; `keyframe`: 6-24x faster scan that finds ~50-80% of the on-screen text; `full` |
| `MEDIA_CACHE_TTL_MIN` / `MEDIA_CACHE_MAX_MB` | `60` / `2048` | Download cache lifetime and size |
| `RESULT_STORE_DIR` | `.cache/results` | Permanent analysis archive |
| `YTDLP_COOKIES_FILE` | | Cookies file for login-gated videos |
| `LOCAL_VIDEO_DIRS` | | Folders local files may come from (`os.pathsep`-separated). Unset: any file in stdio mode, none in HTTP mode |
| `LOCAL_SIDECAR` | `0` | `1` = also save each local file's result next to it as `<file>.videocontext.json`, so it travels with the video |

## Project structure

```
main.py                  # MCP server (stdio / HTTP) + REST API
video_pipeline.py        # scene detection, OCR, captions, image selection, Whisper, timeline merge
media_source.py          # yt-dlp download cache, subtitles, metadata, result archive
utils.py                 # helpers (timestamps, URL validation, image encoding)
test_pipeline_checks.py  # fast self-checks (no downloads)
```

## Testing

```bash
python test_pipeline_checks.py   # prints "checks ok"
```

## Notes

- Only analyze videos you have the right to access. Respect each platform's terms of service.
- First run is slow while models download; later runs reuse them.

## License

[MIT](LICENSE) © 2026 Mochammad Rasya Dimas Chamdani
