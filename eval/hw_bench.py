"""Hardware-profile benchmark: one fresh subprocess per (profile, video), CPU profiles pinned with taskset.

On Colab (cached videos under eval/media, reference subtitles under eval/out/hw/ref/<video>.txt):
    python eval/hw_bench.py --prefetch                       # download model weights once (not timed)
    python eval/hw_bench.py --profiles gpu,cpu4-small --videos kurz
    python eval/hw_bench.py --summary                        # rebuild eval/out/hw/summary.{json,md}

Per run it writes eval/out/hw/<profile>__<video>.json: wall time (total + stages from waktu_proses_detik),
model load time, peak RSS of the process tree (psutil, 0.5 s), peak VRAM (nvidia-smi, 0.5 s, minus the
idle baseline), WER vs manual subtitles (reuses eval/run_eval.normalize), scenes / OCR lines, real-time factor.
Thread pinning emulates the core COUNT only (not a laptop's clock, cache or thermals); RAM is measured, not enforced.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "eval" / "out" / "hw"
GPU = {"CUDA_VISIBLE_DEVICES": ""}  # empty = CPU-only


def cpu(n: int, model: str) -> dict:
    t = str(n)
    return {"threads": n, "model": model, "env": {**GPU, "WHISPER_MODEL": model, "WHISPER_COMPUTE_TYPE": "int8",
            "WHISPER_CPU_THREADS": t, "OCR_CPU_THREADS": t, "OMP_NUM_THREADS": t, "MKL_NUM_THREADS": t}}


PROFILES: dict[str, dict] = {
    "gpu": {"threads": None, "model": "large-v3-turbo", "env": {"WHISPER_MODEL": "large-v3-turbo"}},
    "gpu-int8": {"threads": None, "model": "large-v3-turbo", "env": {"WHISPER_MODEL": "large-v3-turbo", "WHISPER_COMPUTE_TYPE": "int8_float16"}},
    "cpu8-small": cpu(8, "small"),
    "cpu4-small": cpu(4, "small"),
    "cpu2-small": cpu(2, "small"),
    "cpu4-base": cpu(4, "base"),
    "cpu8-turbo": cpu(8, "large-v3-turbo"),
}


def video_by_name(name: str) -> dict:
    return next(v for v in json.loads((ROOT / "eval" / "videos.json").read_text(encoding="utf-8")) if v["name"] == name)


# ---------------------------------------------------------------- child: runs the pipeline once
def child(name: str, out_json: str) -> None:
    import video_pipeline as vp  # imported here so the env set by the parent applies

    video = video_by_name(name)
    t0 = time.perf_counter()
    loaded = vp.preload_models()
    load_sec = time.perf_counter() - t0
    t0 = time.perf_counter()
    result = vp.analyze_video_url(video["url"], refresh=True)
    wall = time.perf_counter() - t0
    timeline = result["timeline"]
    ocr_lines = sum(
        len([p for p in s.get("teks_layar", "").split(" | ") if p.strip() and not p.startswith("(sama")])
        for s in timeline
    )
    Path(out_json).write_text(json.dumps({
        "loaded": loaded, "model_load_sec": round(load_sec, 1), "analysis_wall_sec": round(wall, 1),
        "duration_sec": result["metadata"].get("durasi_detik"), "timings": result.get("waktu_proses_detik"),
        "scenes": len(timeline), "ocr_lines": ocr_lines, "audio_info": result["audio_info"],
        "images": len(result.get("lampiran_gambar", [])),
        "hyp": " ".join(s["text"] for s in result.get("transkrip_lengkap", [])),
    }, ensure_ascii=False), encoding="utf-8")


# ---------------------------------------------------------------- parent: pin, monitor, score
def vram_used_mb() -> float:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5).stdout
        return float(out.split()[0])
    except Exception:
        return 0.0


def run_one(profile: str, name: str) -> dict:
    import psutil

    prof = PROFILES[profile]
    tmp = Path(tempfile.mkdtemp(prefix="hwbench_"))
    env = {**os.environ, **prof["env"], "USE_PLATFORM_SUBTITLES": "0", "MEDIA_CACHE_DIR": str(ROOT / "eval" / "media"),
           "MEDIA_CACHE_TTL_MIN": "100000", "MEDIA_CACHE_MAX_MB": "30000", "RESULT_STORE_DIR": str(tmp / "store"),
           "REPORT_DIR": str(tmp / "reports"), "PYTHONUNBUFFERED": "1"}
    cmd = [sys.executable, str(Path(__file__).resolve()), "--child", name, str(tmp / "child.json")]
    if prof["threads"]:
        cmd = ["taskset", "-c", f"0-{prof['threads'] - 1}"] + cmd
    base_vram = vram_used_mb()
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, env=env, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    log: list[str] = []
    threading.Thread(target=lambda: log.extend(proc.stdout), daemon=True).start()
    ps = psutil.Process(proc.pid)
    peak_rss = peak_vram = 0.0
    while proc.poll() is None:
        try:
            tree = [ps] + ps.children(recursive=True)
            peak_rss = max(peak_rss, sum(p.memory_info().rss for p in tree if p.is_running()) / 2**30)
        except psutil.Error:
            pass
        peak_vram = max(peak_vram, vram_used_mb() - base_vram)
        time.sleep(0.5)
    total = time.perf_counter() - t0
    row = {"profile": profile, "video": name, "threads": prof["threads"], "whisper_model": prof["model"],
           "env": prof["env"], "total_wall_sec": round(total, 1), "peak_ram_gb": round(peak_rss, 2),
           "peak_vram_gb": round(peak_vram / 1024, 2), "exit": proc.returncode}
    cj = tmp / "child.json"
    if proc.returncode == 0 and cj.exists():
        c = json.loads(cj.read_text(encoding="utf-8"))
        hyp = c.pop("hyp")
        row.update(c)
        row["rtf"] = round(row["analysis_wall_sec"] / max(1, row["duration_sec"] or 1), 3)
        row["min_per_10min_video"] = round(row["analysis_wall_sec"] / max(1, row["duration_sec"]) * 10 / 1.0, 2)
        row["wer"] = wer(name, hyp)
    else:
        row["error_tail"] = "".join(log)[-1500:]
    shutil.rmtree(tmp, ignore_errors=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{profile}__{name}.json").write_text(json.dumps(row, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: row.get(k) for k in ("profile", "video", "analysis_wall_sec", "peak_ram_gb", "peak_vram_gb", "wer", "scenes", "ocr_lines", "exit")}), flush=True)
    return row


def wer(name: str, hyp: str) -> float | None:
    ref_file = OUT / "ref" / f"{name}.txt"
    if not ref_file.exists():
        return None
    import jiwer

    sys.path.insert(0, str(ROOT / "eval"))
    from run_eval import normalize

    return round(jiwer.wer(normalize(ref_file.read_text(encoding="utf-8")), normalize(hyp)), 4)


def prefetch() -> None:
    """Download every Whisper model the profiles use (HF cache) so timed runs exclude the download."""
    from faster_whisper import WhisperModel

    for m in sorted({p["model"] for p in PROFILES.values()}):
        t0 = time.perf_counter()
        WhisperModel(m, device="cpu", compute_type="int8")
        print(f"prefetched {m} ({time.perf_counter() - t0:.0f} s)", flush=True)


def summary() -> None:
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(OUT.glob("*__*.json"))]
    base = {r["video"]: r for r in rows if r["profile"] == "gpu" and r.get("scenes")}
    lines = ["| profile | video | wall s | RTF | min/10 min | load s | RAM GB | VRAM GB | WER | scenes (vs gpu) | OCR lines (vs gpu) |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r.get("exit") != 0:
            lines.append(f"| {r['profile']} | {r['video']} | FAILED | | | | {r['peak_ram_gb']} | | | | |")
            continue
        b = base.get(r["video"], {})
        lines.append(f"| {r['profile']} | {r['video']} | {r['analysis_wall_sec']} | {r['rtf']} | {r['min_per_10min_video']} | {r['model_load_sec']} "
                     f"| {r['peak_ram_gb']} | {r['peak_vram_gb']} | {r['wer']} | {r['scenes']} ({b.get('scenes', '-')}) | {r['ocr_lines']} ({b.get('ocr_lines', '-')}) |")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "summary.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    a = sys.argv[1:]
    sys.path.insert(0, str(ROOT))
    if a[:1] == ["--child"]:
        return child(a[1], a[2])
    if "--prefetch" in a:
        return prefetch()
    if "--summary" in a:
        return summary()
    arg = lambda k, d: a[a.index(k) + 1].split(",") if k in a else d  # noqa: E731
    for name in arg("--videos", ["kurz"]):
        for profile in arg("--profiles", list(PROFILES)):
            run_one(profile, name)
    summary()


if __name__ == "__main__":
    main()
