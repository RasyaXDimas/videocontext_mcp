"""Benchmark the pipeline on eval/videos.json: time, accuracy, resources, and agent payload size.

On Colab:  wsl ./colab_dev.sh run "python eval/run_eval.py [name ...]"
Download only (e.g. on the PC when YouTube blocks Colab):  python eval/run_eval.py --download-only [name ...]

Whisper is forced (platform subtitles off) so its transcript can be scored against the
video's manual subtitles (WER). Results: eval/out/<name>.json (full result) + eval/out/summary.json.
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "eval" / "out"
os.environ.setdefault("USE_PLATFORM_SUBTITLES", "0")
os.environ.setdefault("WHISPER_MODEL", "large-v3-turbo")
os.environ.setdefault("MEDIA_CACHE_DIR", str(ROOT / "eval" / "media"))
os.environ.setdefault("MEDIA_CACHE_TTL_MIN", "100000")  # keep test videos between runs
os.environ.setdefault("MEDIA_CACHE_MAX_MB", "30000")
os.environ.setdefault("RESULT_STORE_DIR", str(OUT / "archive"))
sys.path.insert(0, str(ROOT))

import media_source as ms  # noqa: E402  (no torch import: usable for --download-only on the PC)


def normalize(text: str) -> str:
    text = re.sub(r"\[[^\]]*\]|\([^)]*\)|\[\d\d:\d\d(?::\d\d)?\]", " ", text.lower())  # [Music], (laughs), [00:12]
    text = re.sub(r"[^\w\s']|_", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def reference_text(info: dict, lang: str, auto: bool = False) -> str | None:
    """Manual subtitle track `lang` (the reference), or with auto=True the platform's automatic
    captions in that language (a third system to score: what users get when Whisper is skipped)."""
    pool = info.get("automatic_captions" if auto else "subtitles") or {}
    base = lang.split("-")[0] if auto else lang  # named manual tracks look like "en-j3PyPqV-e1s"
    tracks = pool.get(f"{base}-orig") or pool.get(base)
    if not tracks:
        return None
    os.environ["USE_PLATFORM_SUBTITLES"] = "1"
    try:
        given = {"subtitles": {}, "automatic_captions": {lang: tracks}} if auto else {"subtitles": {lang: tracks}, "automatic_captions": {}}
        subs = ms.fetch_subtitles(given, language=lang)
    finally:
        os.environ["USE_PLATFORM_SUBTITLES"] = "0"
    return " ".join(s["text"] for s in subs["segments"]) if subs else None


class ResourceMonitor(threading.Thread):
    """Peak process RSS, mean/peak system CPU, peak GPU memory (nvidia-smi, all processes)."""

    def __init__(self) -> None:
        super().__init__(daemon=True)
        import psutil

        self.proc, self.psutil = psutil.Process(), psutil
        self.stop_flag = threading.Event()
        self.peak_rss = self.peak_gpu = 0.0
        self.cpu: list[float] = []

    def run(self) -> None:
        self.psutil.cpu_percent()
        while not self.stop_flag.wait(1.0):
            self.peak_rss = max(self.peak_rss, self.proc.memory_info().rss / 2**30)
            self.cpu.append(self.psutil.cpu_percent())
            try:
                out = subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=5,
                ).stdout
                self.peak_gpu = max(self.peak_gpu, float(out.split()[0]) / 1024)
            except Exception:
                pass

    def report(self) -> dict:
        self.stop_flag.set()
        self.join()
        return {
            "peak_ram_gb": round(self.peak_rss, 2),
            "peak_gpu_mem_gb": round(self.peak_gpu, 2),
            "cpu_mean_pct": round(sum(self.cpu) / max(1, len(self.cpu)), 1),
            "cpu_peak_pct": round(max(self.cpu, default=0), 1),
        }


def payload_size(result: dict) -> dict:
    """What the MCP tool hands the agent: JSON text + JPEG images (Claude image tokens ~ w*h/750)."""
    import numpy as np
    from PIL import Image

    import video_pipeline as vp

    summary = vp.agent_view(result)
    text_chars = len(json.dumps(summary, ensure_ascii=False))
    images = [f["base64"].split(",", 1)[1] for f in result.get("lampiran_gambar", [])]
    img_tokens = blank = 0
    for b in images:
        im = Image.open(io.BytesIO(base64.b64decode(b)))
        img_tokens += round(im.size[0] * im.size[1] / 750)
        blank += float(np.asarray(im.convert("L")).std()) < 12  # black/flat image wasted on the agent
    return {
        "text_chars": text_chars,
        "text_tokens_est": text_chars // 4,
        "images": len(images),
        "image_kb": round(sum(len(b) * 3 / 4 for b in images) / 1024),
        "image_tokens_est": img_tokens,
        "blank_images": int(blank),
        "contact_sheets": sum(f.get("jenis") == "contact_sheet" for f in result.get("lampiran_gambar", [])),
    }


def evaluate(video: dict) -> dict:
    import jiwer
    import video_pipeline as vp

    row: dict = {"name": video["name"], "case": video["case"]}
    mon = ResourceMonitor()
    mon.start()
    t0 = time.perf_counter()
    try:
        result = vp.analyze_video_url(video["url"], refresh=True)
    except Exception as exc:  # e.g. YouTube blocks the server IP
        row["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        row["resources"] = mon.report()
        return row
    row["wall_sec"] = round(time.perf_counter() - t0, 1)
    row["resources"] = mon.report()
    meta, audio = result["metadata"], result["audio_info"]
    row["duration_sec"] = meta.get("durasi_detik")
    row["realtime_factor"] = round(row["wall_sec"] / max(1, row["duration_sec"] or 1), 3)
    row["timings"] = result.get("waktu_proses_detik")
    row["scenes"] = len(result["timeline"])
    row["audio"] = {k: audio.get(k) for k in ("bahasa_terdeteksi", "metode_bahasa", "keandalan_transkrip", "status", "segmen_diterima", "segmen_dibuang_halusinasi")}
    row["payload"] = payload_size(result)

    hyp = " ".join(s["text"] for s in result.get("transkrip_lengkap", []))
    if video.get("expect_no_speech"):
        row["accuracy"] = {"hallucinated_words": len(normalize(hyp).split())}
    elif video.get("ref_lang"):
        _, info = ms.get_media(video["url"], int(os.getenv("MAX_VIDEO_HEIGHT", "720")))
        ref = reference_text(info, video["ref_lang"])
        if ref:
            r, h = normalize(ref), normalize(hyp)
            row["accuracy"] = {"wer": round(jiwer.wer(r, h), 4), "ref_words": len(r.split()), "hyp_words": len(h.split())}
            auto = reference_text(info, video["ref_lang"], auto=True)
            if auto:
                row["accuracy"]["wer_subtitle_otomatis"] = round(jiwer.wer(r, normalize(auto)), 4)
        else:
            row["accuracy"] = {"error": f"no manual '{video['ref_lang']}' subtitles"}
    elif video.get("compare_auto_lang"):
        # No manual subtitles: Whisper vs the platform's auto captions. Disagreement, not accuracy
        # (both can be wrong), but a large value flags something to check.
        _, info = ms.get_media(video["url"], int(os.getenv("MAX_VIDEO_HEIGHT", "720")))
        auto = reference_text(info, video["compare_auto_lang"], auto=True)
        if auto:
            a, h = normalize(auto), normalize(hyp)
            row["accuracy"] = {"beda_vs_subtitle_otomatis": round(jiwer.wer(a, h), 4), "auto_words": len(a.split()), "hyp_words": len(h.split())}
    (OUT / f"{video['name']}.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    return row


def main() -> None:
    args = sys.argv[1:]
    download_only = "--download-only" in args
    names = [a for a in args if not a.startswith("--")]
    videos = [v for v in json.loads((ROOT / "eval" / "videos.json").read_text()) if not names or v["name"] in names]
    OUT.mkdir(parents=True, exist_ok=True)

    if download_only:
        for v in videos:
            t0 = time.perf_counter()
            path, _ = ms.get_media(v["url"], int(os.getenv("MAX_VIDEO_HEIGHT", "720")))
            print(f"{v['name']}: {path} ({time.perf_counter() - t0:.0f} s)", flush=True)
        return

    import video_pipeline as vp

    t0 = time.perf_counter()
    loaded = vp.preload_models()
    summary = {"env": {**loaded, "model_load_sec": round(time.perf_counter() - t0, 1)}, "videos": []}
    try:
        import torch

        summary["env"]["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        pass
    print(json.dumps(summary["env"]), flush=True)
    for v in videos:
        row = evaluate(v)
        summary["videos"].append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
