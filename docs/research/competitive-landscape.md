# Competitive landscape: video -> agent context (MCP and non-MCP)

Date: 2026-12-21. Scope: open-source tools that turn video into something an LLM agent can use, compared with `videocontext_mcp` (ours). No code was changed or run.

Verification legend: **[V]** = repo metadata (stars, last push, license) read from the GitHub API this session, and README opened. **[M]** = metadata only (README not read, description from the API or from memory). **[U]** = not verified from a primary source (press/search snippet or memory). Stars are a popularity signal, not a quality signal; many MCP repos in this niche have 0-10 stars.

---

## 1. What we have (from reading README, `main.py`, `video_pipeline.py`, `condense.py`, `report.py`)

- 5 tools: `analyze_video_url`, `get_transcript_range`, `search_transcript`, `extract_video_frames`, `make_video_report`. Transports: stdio and Streamable HTTP + REST.
- Input: **http/https URLs only** (`utils.validate_video_url`); no local file path.
- Audio: platform subtitles first (manual or original-language ASR, never machine translations), else faster-whisper (VAD, batched GPU decode, language-ID with title/description/OCR tie-break, hallucination filter, reliability grade).
- Speakers: ECAPA x-vectors + spectral clustering, cut at word level (`condense.diarize`), only for long audio (>= 600 s).
- Visual: OpenCV scene detection (mean absolute gray difference, threshold 22, plus periodic sampling), 240p proxy scan for long videos, RapidOCR, Florence-2 captions, recurring-text stripping, contact sheets, face/sharpness-ranked detail frames.
- Long video: chapter segmentation by embeddings, MMR key sentences, quotes; 2.4 h podcast ~39k -> ~10k text tokens (README, our measurement).
- Agent tools for pull-based reading: range fetch (truncates at 24k chars), dense-embedding search (`condense.search`).
- Archive: permanent per-call result store keyed by `url + all params`; download cache with TTL.
- Human output: self-contained HTML recap (`report.py`) with seek links.
- Evaluation harness in `eval/` (WER, diarization, chapter, QA); QA eval: tool-using agent 100% on all categories at ~1.1 calls/question on the podcast (our `docs/research/qa-results-2026-12-20.md`; the "full transcript" arm also scores 100%, so the claim is "same accuracy, far fewer tokens", not "better than full").

---

## 2. Surveyed projects (15)

| # | Project | Stars / last push / license | What it does | Inputs | ASR / diarization / OCR / vision | Local vs cloud | Hardware | Output for agents | Notable trick |
|---|---|---|---|---|---|---|---|---|---|
| 1 | [OAMaestro/video-vision-mcp](https://github.com/OAMaestro/video-vision-mcp) **[V]** | 9 / 2026-05-02 / MIT | Closest to us: MCP that returns frames + transcript | URLs (yt-dlp), local files | Captions first, else local Whisper on **CPU**; scene-change frames (or 14 even frames); no OCR/diarization/captioning (the agent's own VLM reads the frames) | Fully local | CPU, ~150 MB model | Frame grids + transcript + metadata in one reply; 8 tools | Timestamps **burned into frames**; `overview / detailed / full` modes; `start_time/end_time` section analysis; `cleanup` tool |
| 2 | [granitebps/video-understanding-mcp](https://github.com/granitebps/video-understanding-mcp) **[V]** | 1 / 2026-12-14 / MIT | Sends the (shrunk) video to a video-capable chat endpoint | URL (yt-dlp), direct URL with headers, local path inside allowed dirs; optional `question`, `start/end_seconds` | All done by the remote model (Gemini-class) | **Cloud/gateway** (own key) | Light locally (ffmpeg) | Structured JSON: `answer, summary, speech, on_screen_text, timeline, analysis.warnings` | **Verifies the model really saw the video**: parallel text-only call, compare prompt-token usage, fail with `MEDIA_NOT_PROCESSED` instead of a made-up answer. Question-conditioned analysis |
| 3 | [Eli-xir/youtube-transcript-mcp](https://github.com/Eli-xir/youtube-transcript-mcp) **[V]** | 3 / 2026-08-16 / no license | Caption-first YouTube transcripts with search and jobs | YouTube URL | Captions (manual/auto, labelled `youtube_manual/youtube_auto/whisper`), faster-whisper fallback; no diarization ("no faked speaker labels"); no vision | Local | CPU ok (int8), CUDA optional, no ffmpeg needed | 12 tools; compact `[HH:MM:SS] text` lines, pagination, hard size cap with navigation hints, srt/vtt/json | **SQLite cache keyed by video+language+provider+model+options** (configs coexist); background jobs with stages + cancel; literal/regex/fuzzy search with `&t=` jump links; honest "heuristic" labels on extractive summaries; structured errors `{error, retryable, hint}`; optional local web UI |
| 4 | [jkawamoto/mcp-youtube-transcript](https://github.com/jkawamoto/mcp-youtube-transcript) **[V]** | 509 / 2026-12-05 / MIT | Fetches YouTube captions + metadata | YouTube URL | Captions only | Local, proxy for IP bans | none | Raw text or timestamped segments, auto-chunk at 50,000 chars with paging | Residential/HTTP **proxy support** against YouTube IP blocks (our Colab runs hit exactly this); Docker catalog presence |
| 5 | [anaisbetts/mcp-youtube](https://github.com/anaisbetts/mcp-youtube) **[V]** | 554 / 2026-08-16 / MIT | yt-dlp subtitles to Claude | YouTube URL | Captions only | Local | none | Subtitle text | Minimal: shows that "caption fetch" alone is what most users install |
| 6 | [ZubeidHendricks/youtube-mcp-server](https://github.com/ZubeidHendricks/youtube-mcp-server) **[M]** | 630 / 2026-08-08 / MIT | YouTube Data API: video management, analytics, shorts | YouTube API key | None (metadata/API wrapper) | Cloud API | none | API JSON | Not a video-content understander; listed because it ranks highest for "youtube mcp" |
| 7 | [kwacky1/video-understanding-mcp](https://github.com/kwacky1/video-understanding-mcp) **[V]** | 0 / 2026-11-21 / MIT | "Bounded, provenance-aware" local evidence extraction | Local files only (allowed roots) | whisper.cpp (`ggml-large-v3-turbo-q5_0`, SHA-256-verified download); frames by source-PTS scene + cadence; no OCR/diarization | Fully local, never touches network while processing | CPU | Transcript JSON/Markdown written to caller-chosen dirs | Content-addressed cache with retention limits; absolute-path + allowed-root + symlink-escape checks; cancellable bounded subprocesses; `vu-doctor` readiness check; contract tests on synthetic media |
| 8 | [norton77930/corpus-ingest-core](https://github.com/norton77930/corpus-ingest-core) **[V]** | 2 / 2026-12-08 / MIT | Podcast/video corpus as a local searchable knowledge base | Podcasts, videos | faster-whisper local; rule-based extraction | Local; LLM step opt-in | CPU/CUDA | 35 MCP tools; every hit keeps segment id + timestamp + the sentence said | **Evidence-first, LLM-second**: deterministic outputs by default, LLM outputs written to a separate labelled file; every writing/spending tool defaults to `confirm=false` and returns an action plan |
| 9 | [TwelveLabs MCP server](https://www.twelvelabs.io/blog/twelve-labs-mcp-server) **[U]** (press + vendor blog via search snippets; repo not opened) | n/a | Index / search / analyze / embed via Marengo (embeddings, search) and Pegasus (video-to-text) | Uploaded videos | Proprietary multimodal models | **Cloud, paid** | none locally | MCP tools/resources/prompts | Native video embeddings (no frame/ASR pipeline); semantic search across hours of footage |
| 10 | [byjlw/video-analyzer](https://github.com/byjlw/video-analyzer) **[V]** | 1,633 / 2026-04-19 / Apache-2.0 | OpenCV key frames + Whisper + vision LLM -> narrative description | Local video file | Whisper (confidence check on poor audio); frames described by Llama 3.2 Vision (Ollama) or any OpenAI-compatible API | Local or cloud | Local LLM: 16 GB RAM min, 12 GB VRAM or Apple M 32 GB (their README) | JSON with per-frame analyses + final description | **Each frame's analysis gets the previous frames' context** (chronological narrative); first frame sets the scene; prompt templates are editable |
| 11 | [HKUDS/VideoRAG (Vimo)](https://github.com/HKUDS/VideoRAG) **[V]** (README skimmed; paper arXiv 2502.01549 not read) | 3,556 / 2026-03-18 / NOASSERTION | Graph-driven multimodal retrieval over extreme-long videos; desktop app "Vimo" | Local videos | Captions/ASR + visual features into a knowledge graph (nano-graphrag/LightRAG lineage) | Local, single RTX 3090 class GPU claimed | 24 GB-class GPU | Retrieval-augmented answers | Index once, answer many questions; reports gains on Video-MME long split (their table) |
| 12 | [Breakthrough/PySceneDetect](https://github.com/Breakthrough/PySceneDetect) **[V]** metadata; detector list from memory **[U]** | 5,858 / 2026-12-20 / BSD-3 | Scene cut/transition detection library | Video file | n/a | Local | CPU | Scene list/timecodes | Detectors: content (HSV delta), **adaptive (score relative to rolling average of neighbouring frames)**, threshold (fade), histogram, hash; `downscale` option |
| 13 | [m-bain/whisperX](https://github.com/m-bain/whisperX) **[V]** | 27,002 / 2026-11-21 / BSD-2 | Batched faster-whisper + wav2vec2 forced alignment + pyannote diarization | Audio/video file | VAD-batched ASR ("70x realtime"), phoneme alignment for word timestamps, pyannote speaker labels (HF token + licence acceptance) | Local | < 8 GB GPU for large-v2 (their claim) | Word-timed segments with speaker labels | VAD preprocessing cuts hallucination with no WER loss; new context-aware batching (their preprint, not read) |
| 14 | [pyannote/pyannote-audio](https://github.com/pyannote/pyannote-audio) **[M]** | 10,923 / 2026-12-03 / MIT | State-of-the-art neural diarization toolkit | Audio | Segmentation + embedding + clustering, overlap-aware | Local (gated model weights) | GPU preferred | RTTM-like turns | Overlapped-speech handling, which our windowed ECAPA + clustering does not do |
| 15 | [k2-fsa/sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) **[M]** | 16,732 / 2026-12-20 / Apache-2.0 | ONNX runtime for ASR, VAD, speaker diarization/embedding, no PyTorch | Audio | Many ASR/diarization models exported to ONNX | Local, CPU-first | Phones/RPi to GPUs | Text/turns | Torch-free CPU path; relevant to our "consumer device" goal |

Also seen and not selected: binh234/video2slides (67 stars, last push 2024-03-14, MIT) **[M]**, a dated slide extractor; MuseLinn/MusePi, OAMaestro-like "video MCP" repos with 0-3 stars, and several Whisper+Ollama summarizers with 0 stars.

Landscape in one sentence: the MCP side splits into (a) **caption/transcript fetchers** (#3-#5, large user base, no vision), (b) **"send it to a cloud VLM"** wrappers (#2, #9), and (c) **frames + Whisper for the agent's own eyes** (#1, #7). The non-MCP side is dominated by LLM-narration pipelines (#10) and RAG indexes (#11). We found no other repo combining OCR + scene captions + diarization + long-video condensation + HTML recap in one local MCP; absence from search is not proof, so treat this as "not found", not "does not exist".

---

## 3. Comparison matrix

Y = yes, p = partial, - = no, ? = not verified. Columns: **Ours**, OAM = video-vision-mcp (#1), GRA = granitebps (#2), ELI = Eli-xir (#3), JKA = jkawamoto (#4), KWA = kwacky1 (#7), COR = corpus-ingest-core (#8), BYJ = video-analyzer (#10), VRAG = VideoRAG (#11), WX = WhisperX (#13).

| Feature | Ours | OAM | GRA | ELI | JKA | KWA | COR | BYJ | VRAG | WX |
|---|---|---|---|---|---|---|---|---|---|---|
| MCP server | Y | Y | Y | Y | Y | Y | Y | - | - | - |
| Fully local, no API key | Y | Y | - | Y | Y | Y | Y | Y (Ollama) | Y | Y |
| URL input (yt-dlp, multi-platform) | Y | Y | Y | YouTube | YouTube | - | p | - | - | - |
| Local file input | **-** | Y | Y | - | - | Y | Y | Y | Y | Y |
| Platform subtitles first | Y | Y | - | Y | Y | - | ? | - | ? | - |
| Local ASR fallback | Y (faster-whisper+VAD) | Y (CPU Whisper) | remote | Y | - | Y (whisper.cpp) | Y | Y | Y | Y |
| ASR hallucination filter / reliability grade | Y | - | - | p | - | - | ? | p (confidence check) | ? | p (VAD) |
| Speaker diarization | Y (long audio) | - | - | - (by design) | - | - | ? | - | - | Y (pyannote) |
| On-screen text OCR | Y (RapidOCR) | - | remote | - | - | - | - | - | ? | - |
| Per-scene visual caption | Y (Florence-2) | - (agent VLM) | remote | - | - | - | - | Y (Llama Vision) | Y | - |
| Scene-change keyframes | Y | Y | - | - | - | Y | - | p (diff threshold) | ? | - |
| Images returned to the agent (sheets/frames) | Y (contact sheets) | Y (grids) | - | - | - | files | - | - | - | - |
| Long-video condensation (chapters, key sentences) | **Y** | - | - | p (extractive, heuristic) | paging only | - | p | - | Y (graph index) | - |
| Pull tools: range + search | Y (dense) | p | - | Y (literal/regex/fuzzy) | paging | - | Y (35 tools) | - | Y | - |
| Question-conditioned analysis | - | - | **Y** | - | - | - | Y | p (prompt) | Y | - |
| Analyze a time sub-range | - | Y | Y | Y | Y | Y | ? | ? | - | - |
| Progress / background jobs / cancel | **-** | - | - | Y | - | Y (cancellable) | ? | - | - | - |
| Dry-run / cost preview | **-** | - | - | - | - | - | **Y** | - | - | - |
| Persistent cache | Y (archive + download) | temp only | - | Y (SQLite, per-config) | ? | Y (content-addressed) | Y (SQLite) | - | Y (index) | - |
| Human-facing recap (HTML) | **Y** | - | - | optional web UI | - | - | ? | - | desktop app | - |
| Built-in accuracy eval (WER, QA) | **Y** | - | - | compare-transcripts tool | - | contract tests | 3,500 tests (unit) | - | paper benchmarks | paper |
| Path safety (allowed roots) | n/a (URL only) | ? | Y | ? | n/a | Y | ? | ? | ? | ? |
| Proxy support vs IP blocks | cookies file only | cookies | - | ? | **Y** | - | - | - | - | - |

---

## 4. Where we are ahead (with evidence)

1. **Only entry covering the whole "what is on screen + what is said + who said it" stack locally.** From the READMEs opened: no other surveyed MCP does OCR (#1, #3, #4, #5, #7 have none; #2 delegates everything to a remote model), and none does per-scene captions locally except non-MCP #10 (which needs 12 GB VRAM-class hardware for its default vision model per its README). Evidence is the matrix above; caveat: we surveyed ~15 repos, not the whole ecosystem.
2. **Long-video condensation with measured fidelity.** README: 2.4 h podcast ~39k -> ~10k text tokens; QA eval: tool-using agent 100% overall at 1.13 calls/question on the podcast, versus 17-22% for first-N-minutes / uniform-sampled / summary-only baselines (`qa-results-2026-12-20.md`, our data, n small; the `full` transcript arm is also 100%, so we claim cost reduction, not accuracy gain). Competitor equivalents are either paging (#4: 50k-char chunks, the agent still reads everything), heuristic extractive summaries labelled as such (#3), or a heavy graph index on a 24 GB-class GPU (#11).
3. **Low-resource visual scan design.** 240p proxy + keyframe-only decode (`_scan_frames`, PyAV `skip_frame=NONKEY`): 2.4 h podcast 712 s -> 280 s on a T4 (README, our measurement); and our own docs quantify what keyframe-only loses (17-48% of text lines in `consumer-device-efficiency.md`). No surveyed repo reports an equivalent speed/recall trade-off.
4. **Transcript honesty features.** Hallucination filtering + reliability grade + language-ID tie-break from title/description/OCR + never using machine-translated subtitles. #3 has honest labelling of source (`youtube_manual/auto/whisper`) but not ASR-side filtering; #13 has VAD but no grade.
5. **Human-facing output (`make_video_report`).** Self-contained HTML with chapters, clickable scene collage, transcript. Only #3 (separate local web UI, needs a running server) and #11 (desktop app, 24 GB-class GPU) come close; no surveyed MCP returns a shareable artifact.
6. **A measurement culture.** `eval/` contains WER, diarization (DER-style), chapter and QA harnesses. Among surveyed MCPs, only #7 has contract tests (of protocol, not accuracy) and #8 unit tests; none ships accuracy numbers on real videos.
7. **Result archive survives dead links** (permanent store). Closest rival caches are #3 (SQLite) and #7 (content-addressed); both are keyed finer than ours (see gap below), but ours is the only one stated to be permanent by design.

## 5. Where we are behind (concrete gaps)

1. **No local-file input.** `validate_video_url` rejects anything but http/https. #1, #2, #7, #8, #10 accept local files. Users with a screen recording or lecture file cannot use us.
2. **Cache key is too coarse.** The archive key is `url + repr(all params)`: changing `max_scenes` re-runs a 155 s Whisper pass (our own note in `consumer-device-efficiency.md`). #3 keys by `video+language+provider+model+options`; #7 is content-addressed.
3. **No time-range analysis.** #1, #2, #7 accept `start/end`. For a 2 h video where the user cares about minutes 40-55, we pay full price.
4. **No question-conditioned mode.** #2 and #8 steer analysis with a question. We compensate with `search_transcript`, but visual budget (which scenes get OCR/captions) is not question-aware.
5. **No progress reporting, no cancel, no job model.** Analysis of long videos blocks one tool call; MCP clients commonly time out. #3 has staged jobs with cancel; #7 has cancellable subprocesses.
6. **Search is dense-only** (`condense.search`: embedding dot product). Exact names, numbers, code identifiers and acronyms are the weak spot of dense retrieval; #3 offers literal/regex/fuzzy with jump links.
7. **Range fetch truncates without continuation** (`transcript_range`, `max_chars=24000` then "dipotong"). #4 and #3 page with an offset/next hint so the agent can continue.
8. **No dry-run / cost preview.** On consumer hardware an agent can accidentally start a 20-minute job. #8 returns an action plan unless `confirm=true`.
9. **Scene detector is a single global threshold** (mean abs gray diff >= 22, `video_pipeline.py` ~L508). PySceneDetect's adaptive detector exists precisely because a fixed threshold misfires on camera motion, flashes and fades. (Impact on our data not measured; `eval/scan_compare.py` can measure it.)
10. **Diarization is windowed and overlap-blind** (ECAPA + spectral clustering, no overlapped-speech handling, only for audio >= 600 s) versus pyannote (#14). Acceptable by design for a resource-light tool; flag for users with meetings.
11. **No proxy support for YouTube IP blocks** (we have cookies only). #4 builds this in; our Colab testing hit this wall.
12. **No ecosystem presence**: not installable via `npx`/`uvx`, no PyPI package, no Docker catalog listing. #1/#2 install with one `npx` line; #4 is in Docker's MCP catalog. Install friction on Windows (torch, CUDA wheels, ffmpeg) is our largest adoption cost.
13. **No "did the tool really work" signals for the agent beyond our reliability grade.** #2's media-processed check is cloud-specific, but the idea (explicit machine-readable failure instead of a plausible-looking empty result) applies when OCR/captioning silently yields nothing.

---

## 6. Observe, imitate, modify: ranked adoption list

Ranking weights: consumer-device friendliness (no new heavy dependency, saves compute) x user value x low accuracy risk, then effort.

### 1. Stage-level cache keys (effort **S**, risk none)
- **Source:** #3 Eli-xir (SQLite key = video + language + provider + model + options, configs coexist) and #7 kwacky1 (content-addressed probe/transcript/frames).
- **Adapt:** split the archive into per-stage entries: `transcript:{video_id, lang, task, whisper_model}`, `visual:{video_id, scene_threshold, periodic_interval}`, `condensed:{video_id, transcript_hash, CONDENSE_TOKENS}`. Keep the current whole-result archive as an index that references stage keys.
- **Touches:** `video_pipeline.analyze_video_url` (archive key construction), `media_source.save_result/load_result/_result_path`.
- **Benefit:** changing a rendering parameter no longer repeats the 155 s ASR pass; biggest win for users on weak hardware, where repeats are costly. Zero accuracy risk (same computation, reused).

### 2. `dry_run` preview before heavy work (effort **S-M**, risk none)
- **Source:** #8 corpus-ingest-core (`confirm=false` returns an action plan) and #3 (`youtube_video_metadata` before transcription).
- **Adapt:** `analyze_video_url(..., dry_run=True)` returns duration, whether subtitles exist (so ASR would be skipped), cache status per stage (from item 1), detected device profile, and an *estimated* time/VRAM range from a small table we already measure on T4. No models loaded.
- **Touches:** `main.analyze_video_url` signature + `video_pipeline.analyze_video_url` early exit using `media_source.fetch_subtitles` / `source_metadata` (metadata-only yt-dlp call).
- **Benefit:** agents can choose `scan_mode`/range before burning 10+ minutes on a laptop; also doubles as a "will this URL work" check. Estimates must be labelled as estimates.

### 3. Time-range analysis `start_sec` / `end_sec` (effort **M**, risk low)
- **Source:** #1 and #2 (`start_time/end_time`, `start_seconds/end_seconds`; #2 notes a short range also gives more detail for fast motion).
- **Adapt:** cut the audio with PyAV seek (already a dependency) before Whisper, and seek the scan (`_scan_frames`) to the range; offset all timestamps back to source time (as #2 does). Include range in stage keys (item 1) so full-video cache is reused for sub-ranges when present.
- **Touches:** `analyze_video_url`, `transcribe_audio_detailed` (audio slice), `extract_visual_context` / `_scan_frames` (start offset), `report.build` (range banner).
- **Benefit:** minutes instead of an hour for "what happens at 40-55 min"; best resource saving of any item. Risk: boundary effects (a sentence cut at range edges; diarization needs enough audio); mitigate by padding 2-5 s.

### 4. Hybrid search: lexical + dense with rank fusion, plus jump links (effort **S**, risk low)
- **Source:** #3 (literal/regex/fuzzy search with context and `&t=SECONDSs` links).
- **Adapt:** in `condense.search`, add a cheap lexical score (token overlap/BM25-style on the already-split sentences, stdlib `re`/`collections`; optional `difflib` fuzzy for typos) and fuse with the dense score by reciprocal-rank fusion; quoted queries or regex-looking queries go lexical-first. Append a `?t=` deep link to each hit when the platform supports it (`report._seek` already knows how).
- **Touches:** `condense.search`, `video_pipeline.transcript_tool`, `main.search_transcript`.
- **Benefit:** exact names/numbers/code identifiers stop being missed by the dense model; no new dependency. Validate on `eval/qa/` (the QA `angka` and `fakta` categories are the ones that should move) before shipping.

### 5. Pagination for `get_transcript_range` (effort **S**, risk none)
- **Source:** #4 (50k-char chunks with paging) and #3 (hard cap with navigation hints).
- **Adapt:** return `{text, next_start_sec, total_chars}` style continuation (as a trailing line, to keep string output) instead of cutting at 24,000 chars with a dead end.
- **Touches:** `condense.transcript_range`, `main.get_transcript_range`.
- **Benefit:** agents can read a 40-minute chapter without guessing smaller ranges; reduces wasted calls.

### 6. Adaptive scene threshold (effort **M**, risk medium, measurable)
- **Source:** #12 PySceneDetect adaptive detector (compare each frame's score to a rolling average of its neighbours; the exact algorithm should be confirmed in its docs before copying **[U]**).
- **Adapt:** implement in-house (no dependency): keep the last N `diff_score` values in `extract_visual_context`; flag a cut when `diff >= max(scene_threshold, k * rolling_median)`, so high-motion footage stops over-splitting and quiet slide decks keep their subtle cuts. Optionally add a cheap HSV-histogram distance as a second signal.
- **Touches:** `video_pipeline.extract_visual_context` (~L508 `diff_score` logic), `_select_priority_candidates`.
- **Benefit:** fewer wasted OCR/caption calls on sports/handheld footage (OCR + Florence are the expensive stage), better recall on slow-fade lecture slides. Risk: scene counts change, so rerun `eval/scan_compare.py` on the slides/anim/messi samples and gate on OCR-line recall before merging.

### 7. Local-file input with allowed roots (effort **M**, risk low)
- **Source:** #7 and #2 (absolute path + allowed-root + symlink-escape checks; #2 and #1 accept local files).
- **Adapt:** accept `file:///` or an absolute path only when inside `VIDEO_ALLOWED_DIRS` (default: none, so stdio-local users opt in; HTTP mode keeps URL-only to avoid server-side file reads). Resolve with `Path.resolve()` and reject escapes. Subtitles are absent, so ASR path applies; archive key uses file hash (size + mtime + first MB) instead of URL.
- **Touches:** `utils.validate_video_url`, `media_source.get_media` / `get_scan_proxy`, `analyze_video_url`.
- **Benefit:** unlocks screen recordings, meetings, lectures: probably our largest unserved use case. Security is the real risk, hence the allow-list default-off.

### 8. Progress notifications and cancel for long runs (effort **M**, risk low)
- **Source:** #3 (stages: fetching metadata -> captions -> downloading -> transcribing -> indexing, with cancel) and #7 (cancellable bounded subprocesses).
- **Adapt:** use MCP progress notifications from the FastMCP `Context` inside `analyze_video_file` stage boundaries (we already time them via `_tick`); no background-job database. Honour client cancellation between stages.
- **Touches:** `main.analyze_video_url` (add `ctx`), `video_pipeline.analyze_video_file` stage loop.
- **Benefit:** fewer client timeouts and a visible "stage 3/6" on slow laptops; zero accuracy effect. Whether each MCP client renders progress varies **[U]**.

### 9. Proxy setting for YouTube IP blocks (effort **S**, risk none)
- **Source:** #4 (proxy support: Webshare/ScrapingAnt/standard HTTP).
- **Adapt:** pass `YTDLP_PROXY` through to `yt_dlp` options and document it next to `YTDLP_COOKIES_FILE`.
- **Touches:** `media_source._download`, `fetch_subtitles`.
- **Benefit:** fixes the main failure we hit on Colab and cloud VMs. Respect platform terms of service; document that.

### 10. Source/provenance tags on every transcript line the agent sees (effort **S**, risk none)
- **Source:** #8 (segment id + timestamp on every claim) and #3 (`youtube_manual/youtube_auto/whisper` label).
- **Adapt:** we have `sumber_transkrip` once per video; add a short per-chapter/per-hit marker (`[sub]`/`[asr]`) and the reliability grade next to search hits, so agents can weigh quotes. Keep key names Indonesian per the output contract.
- **Touches:** `condense._line`, `condense.search`, `video_pipeline._agent_notes`.
- **Benefit:** cheaper agent decisions about trusting a quote; tiny token cost.

### Considered and rejected
- **Send frames to a remote video LLM (#2, #9):** violates our "everything local, no key" selling point; offer only as an optional hook later.
- **WhisperX wav2vec2 forced alignment / pyannote (#13, #14):** extra models (wav2vec2 per language, gated HF weights, torch-heavy); we already get word times from faster-whisper `word_timestamps`. Revisit pyannote only if overlapped speech becomes a user complaint.
- **Per-frame LLM narration with previous-frame context (#10):** needs a 10 GB+ VLM for the best quality; Florence-2 is not instruction-following, so "pass the previous caption" does not apply. Cheaper variant already covered by our recurring-scene suppression.
- **Graph RAG index (#11):** requires 24 GB-class GPU and a heavy stack; our chapter condensation + search tools reach 100% on our QA set at ~1 call per question.
- **Burned-in timestamps on frames (#1):** our contact sheets already carry labelled timestamps; could be revisited for detail frames if agents misread time (not observed).

---

## 7. Suggested order of work

1 (stage cache) -> 5 (pagination) -> 4 (hybrid search, validate on `eval/qa`) -> 2 (dry-run, needs 1) -> 3 (range) -> 9 (proxy) -> 10 (provenance) -> 6 (adaptive scene, gated by `scan_compare`) -> 7 (local files) -> 8 (progress).

---

## 8. Sources

Primary, opened this session (GitHub API metadata + README):
- https://github.com/OAMaestro/video-vision-mcp
- https://github.com/granitebps/video-understanding-mcp
- https://github.com/Eli-xir/youtube-transcript-mcp
- https://github.com/jkawamoto/mcp-youtube-transcript
- https://github.com/anaisbetts/mcp-youtube
- https://github.com/kwacky1/video-understanding-mcp
- https://github.com/norton77930/corpus-ingest-core
- https://github.com/byjlw/video-analyzer
- https://github.com/HKUDS/VideoRAG (README only; paper https://arxiv.org/abs/2502.01549 **not read**)
- https://github.com/m-bain/whisperX (README grep only)

Metadata only (stars/date/license/description from API; README not read): 
- https://github.com/ZubeidHendricks/youtube-mcp-server
- https://github.com/pyannote/pyannote-audio
- https://github.com/k2-fsa/sherpa-onnx
- https://github.com/SYSTRAN/faster-whisper
- https://github.com/Breakthrough/PySceneDetect (README fetch failed; detector list and adaptive-detector behaviour are from memory, unverified)
- https://github.com/binh234/video2slides

Not verified from a primary source (web-search snippets only):
- https://www.twelvelabs.io/blog/twelve-labs-mcp-server
- https://aws.amazon.com/bedrock/twelvelabs/ (model availability on Bedrock)

Our own evidence: `README.md`, `docs/research/qa-results-2026-12-20.md`, `docs/research/consumer-device-efficiency.md`, `docs/research/long-video-condensation.md`, source files cited inline.

Stars/dates were read on 2026-12-21 and will drift. The claim "no other repo combines X" reflects `gh search` and web results for the queries tried (video mcp, youtube transcript mcp, video understanding mcp, whisper summarizers, video2slides, twelvelabs), not an exhaustive crawl.
