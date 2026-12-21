# Hardware benchmark, 2026-12-21

Goal: measure how `videocontext_mcp` runs on consumer-like hardware profiles so the README can state hardware requirements.
Harness: `eval/hw_bench.py` (one fresh subprocess per profile x video). Raw data: `eval/out/hw/<profile>__<video>.json`, table: `eval/out/hw/summary.md`.

## Test machine (Google Colab, L4 runtime)

| item | value |
|---|---|
| CPU | Intel Xeon @ 2.20 GHz, 1 socket, 6 cores / 12 vCPUs (2 threads per core), L3 38.5 MiB |
| RAM | 52 GB (nothing enforced; RAM numbers below are measured peaks) |
| GPU | NVIDIA L4, 23 GB VRAM, driver 580.82.07 |
| Disk | 236 GB overlay |
| Software | CTranslate2 4.9.4, faster-whisper 1.2.1, torch 2.14.1+cu130, Python 3.13 |

## Method and limits

- Videos (cached MP4, 720p, YouTube platform subtitles off so Whisper is forced): `kurz` (469 s, animation + music under narration, WER reference = manual EN subtitles) and `ted` (1203 s, stage talk, manual EN subtitles). A 240p scan proxy was pre-made with ffmpeg on the VM (not timed), because YouTube blocks Colab and the pipeline would otherwise fall back to scanning 720p.
- CPU profiles: `CUDA_VISIBLE_DEVICES=""`, `taskset -c 0-(N-1)`, `WHISPER_CPU_THREADS=OCR_CPU_THREADS=OMP_NUM_THREADS=MKL_NUM_THREADS=N`, `WHISPER_COMPUTE_TYPE=int8`.
- Timing = `analyze_video_url(refresh=True)` after `preload_models()` (model load reported separately, weights already on disk). Peak RAM = sum of RSS of the process tree (shared pages counted per process, so slightly pessimistic). Peak VRAM = nvidia-smi minus idle baseline.
- **Limits:** thread pinning emulates core *count* only, not a laptop's clock, memory bandwidth, or thermal throttling. The 12 vCPUs are 6 physical cores with hyper-threading; `taskset 0-3` most likely maps to 2 physical cores, `0-7` to 4. Real laptop cores are usually faster per thread than this 2.2 GHz Xeon, so absolute CPU numbers here are probably conservative, but scaling across N is distorted. One run per cell (no repeats): expect roughly +-15 % noise (for example `cpu8-small` on `ted` was slower than `cpu4-small`, which is contention/HT, not a real regression). My polling of the VM during runs may also have added some noise. No real 4 GB or 8 GB RAM limit was enforced; the peak numbers say what you need, not what was tested under pressure.

## Results

RTF = analysis seconds / video seconds. "min/10 min" = minutes of processing per 10 minutes of video. Scenes and OCR lines are compared to the GPU run of the same video.

| profile | video | wall s | RTF | min/10 min | load s | RAM GB | VRAM GB | WER | scenes (gpu) | OCR lines (gpu) |
|---|---|---|---|---|---|---|---|---|---|---|
| gpu (turbo fp16) | kurz | 27.1 | 0.058 | 0.58 | 31.6 (cold) | 4.55 | 4.35 | 16.8 % | 32 (32) | 70 (70) |
| gpu (turbo fp16) | ted | 30.7 | 0.026 | 0.26 | 9.3 | 3.20 | 4.57 | 6.6 % | 60 (60) | 9 (9) |
| gpu-int8 (turbo int8_float16) | kurz | 17.9 | 0.038 | 0.38 | 10.2 | 3.61 | 3.70 | 16.9 % | 32 | 70 |
| gpu-int8 | ted | 29.8 | 0.025 | 0.25 | 10.6 | 3.67 | 3.96 | 6.6 % | 60 | 9 |
| cpu8-turbo (int8) | kurz | 213.4 | 0.455 | 4.55 | 10.7 | 5.49 | 0 | 17.5 % | 32 | 95 (70) |
| cpu8-turbo | ted | 427.6 | 0.355 | 3.55 | 10.3 | 5.66 | 0 | 6.4 % | 60 | 6 (9) |
| cpu8-small | kurz | 187.4 | 0.400 | 4.00 | 8.0 | 4.32 | 0 | 17.4 % | 32 | 95 (70) |
| cpu8-small | ted | 448.8 | 0.373 | 3.73 | 8.1 | 4.53 | 0 | 9.3 % | 60 | 6 (9) |
| cpu4-small | kurz | 211.9 | 0.452 | 4.52 | 8.1 | 4.54 | 0 | 17.4 % | 32 | 95 (70) |
| cpu4-small | ted | 377.9 | 0.314 | 3.14 | 8.0 | 4.44 | 0 | 9.3 % | 60 | 6 (9) |
| cpu4-base | kurz | 171.7 | 0.366 | 3.66 | 7.5 | 3.98 | 0 | 18.6 % | 32 | 95 (70) |
| cpu4-base | ted | 292.3 | 0.243 | 2.43 | 7.2 | 4.35 | 0 | 10.8 % | 60 | 6 (9) |
| cpu2-small | kurz | 299.7 | 0.639 | 6.39 | 8.1 | 4.32 | 0 | 17.4 % | 32 | 95 (70) |
| cpu2-small | ted | 585.2 | 0.486 | 4.86 | 8.3 | 4.63 | 0 | 9.3 % | 60 | 6 (9) |

Not run: a 20-minute video on `cpu8-turbo` beyond `ted`, and the `grey` video (budget/time; not needed for the sizing).

### Stage breakdown (seconds, `ted`)

Visual and audio run in parallel, so total ~ the slower branch (on CPU they also fight for the same cores).

| profile | scan | OCR | captions (55 frames) | ASR | total |
|---|---|---|---|---|---|
| gpu | 12.3 | 8.6 | 7.8 | 13.5 | 30.7 |
| cpu8-small | 11.2 | 15.0 | 166 | 254 | 449 |
| cpu4-small | 14.0 | 12.3 | 197 | 152 | 378 |
| cpu2-small | 23.8 | 16.1 | 322 | 221 | 585 |
| cpu4-base | 13.2 | 12.5 | 198 | 66 | 292 |
| cpu8-turbo | 13.7 | 19.6 | 288 | 417 | 428 |

Reading: on GPU everything is seconds. On CPU the Florence-2 captioning (~3-6 s per frame) and Whisper ASR dominate and compete for the same cores; the cost is roughly (caption work + ASR work) / cores, which explains why 8 pinned threads (4 physical cores) did not beat 4 threads by much. The cheapest CPU speed-up is a smaller Whisper model or fewer captions, not more threads.

## Findings, knobs and possible bugs

1. **OCR output differs between CPU and GPU**: same scenes, but `kurz` gave 95 OCR lines on CPU vs 70 on GPU, and `ted` 6 vs 9. Cause not investigated (likely the OCR engine/precision path differs by device or the confidence threshold interacts with it). Worth checking `ocr` code for device-dependent behaviour; the README should not promise identical OCR on CPU.
2. **GPU is mostly idle on long speech-heavy videos**: `ted` took ~30 s whether turbo ran fp16 or int8_float16, because scan/OCR/caption (visual branch) is the bottleneck, not ASR. `int8_float16` saves ~0.4-0.6 GB VRAM (peak 3.7-4.0 vs 4.35-4.57 GB) and no real time on `ted`; on `kurz` it was faster (17.9 vs 27.1 s) mainly because the baseline run included warm-up of OCR/GPU kernels (OCR 12.3 s vs 4.5 s), so treat that gap as cold-start noise.
3. **Cold start**: the very first run after VM boot spent 31.6 s loading models vs 8-11 s later. Quote ~10 s for a warm start.
4. **CPU turbo is not much slower than small** at 8 threads (3.6 vs 3.7 min per 10 min of video on `ted`) and is clearly more accurate (WER 6.4 % vs 9.3 %), at +1.2 GB RAM. On 4 or fewer cores, `small` or `base` is the better trade.
5. **WER on `kurz` (~17 %)** is dominated by music under narration, not by the hardware: all profiles score 16.8-18.6 %.
6. **Possible knob** (not implemented, per rules): a `CAPTION_MAX_FRAMES` / `CAPTION=0` switch (or lower `MAX_SCENES`) for CPU-only machines, since captioning is 55-70 % of CPU wall time. Also a way to run ASR and captioning sequentially on <=4 threads to avoid oversubscription, and to default `WHISPER_CPU_THREADS` to the core count instead of 0.
7. Environment quirk: `colab_dev.sh` polling `run` commands while a CPU-heavy job runs can stall for minutes (VM contended); poll sparingly.

## README section (ready to paste)

```markdown
## Hardware requirements

videocontext runs on a GPU or CPU-only. Numbers below were measured on a Colab VM (Intel Xeon 2.2 GHz, 6 cores / 12 threads, 52 GB RAM, NVIDIA L4) with the processes pinned to N threads to emulate smaller CPUs; a real laptop will differ (clock, thermals). "min per 10 min" = processing minutes for 10 minutes of video; the first call after startup adds ~10 s for model loading (30 s on a cold disk), and the first run also downloads the model weights (size not measured here; roughly a few GB).

| Tier | Hardware | Settings | RAM (peak) | VRAM (peak) | Time per 10 min of video | Transcript WER* |
|---|---|---|---|---|---|---|
| Fast | NVIDIA GPU with >= 6 GB VRAM (tested: L4) | defaults (`WHISPER_MODEL=large-v3-turbo`) | ~4.5 GB | ~4.5 GB | ~0.3-0.6 min | 6.6 % |
| Fast, low VRAM | NVIDIA GPU with 4-6 GB VRAM | `WHISPER_COMPUTE_TYPE=int8_float16` | ~3.7 GB | ~4.0 GB | ~0.3-0.4 min | 6.6 % |
| Recommended CPU | 8 threads (4 cores+), 8 GB RAM | `CUDA_VISIBLE_DEVICES=` `WHISPER_MODEL=large-v3-turbo` `WHISPER_COMPUTE_TYPE=int8` `WHISPER_CPU_THREADS=8` `OCR_CPU_THREADS=8` | ~5.7 GB | none | ~3.5-4.5 min | 6.4 % |
| CPU, balanced | 4 threads, 8 GB RAM | `WHISPER_MODEL=small` + int8, threads = 4 | ~4.5 GB | none | ~3-4.5 min | 9.3 % |
| CPU, fastest | 4 threads, 8 GB RAM | `WHISPER_MODEL=base` + int8, threads = 4 | ~4.4 GB | none | ~2.5-3.7 min | 10.8 % |
| Minimum | 2 threads, 8 GB RAM | `WHISPER_MODEL=small` + int8, threads = 2 | ~4.6 GB | none | ~5-6.5 min | 9.3 % |

*Measured on a 20-minute English talk against manual subtitles; music-heavy audio scores worse on every tier (~17 % on an 8-minute video with music under narration).

Notes
- Disk: a few GB for model weights (not measured) plus the cached video (default cache cap 2 GB, see `MEDIA_CACHE_MAX_MB`).
- 8 GB of system RAM is enough on CPU (peak ~5.7 GB with large-v3-turbo); 16 GB is comfortable. A 4 GB machine was not tested.
- A GPU is not required, but CPU-only is 8-15x slower. Set `CUDA_VISIBLE_DEVICES=` to force CPU.
- On CPU, most time goes to image captioning and Whisper competing for the same cores; adding threads beyond ~4 physical cores helps little.
- Scene detection, scene count and timeline structure are identical across tiers; on-screen text (OCR) can differ slightly between CPU and GPU runs.
- If the video has platform subtitles (default `USE_PLATFORM_SUBTITLES=1`), Whisper is skipped and the audio cost above largely disappears.
```

(The last note about skipping Whisper is from the pipeline code path `use_subs`; it was not benchmarked here.)

## Follow-up experiments (2026-12-21, Colab T4)

**Skip captioning of near-duplicate frames** (`eval/caption_dup_eval.py`, mean gray diff < 6 vs any captioned frame). Rejected and removed:

| video | caption calls off → on | caption s (GPU) | descriptions kept |
|---|---|---|---|
| kurz | 30 → 30 | 12.3 → 6.1 (warm-up noise) | 29/29 |
| ted | 55 → 55 | 9.8 → 9.6 | 40/40 |
| id_podcast | 60 → 51 | 12.6 → 11.0 | 6/8 |

The scan already drops near-duplicate frames, so there is little left to skip, and on the podcast it lost 2 of 8 descriptions.

**Keyword boost in `search_transcript`** (`eval/search_eval.py`, hit = a returned line within 45 s of the QA gold evidence, top 6). Adopted with weight 0.1:

| video (questions) | weight 0: hit@6 / top-1 | 0.1: hit@6 / top-1 |
|---|---|---|
| anim (15) | 15 / 12 | 15 / 13 |
| id (12) | 12 / 12 | 12 / 12 |
| podcast (30) | 27 / 13 | 27 / 21 |
| slides (24) | 24 / 15 | 23 / 17 |

Top-1 rises from 52 to 63 of 81; one slides question drops out of the top 6.
