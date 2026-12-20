"""Compare scan modes on long videos: scan time, scenes, and recall of on-screen text lines
versus the full-scan result already in eval/out/<name>.json.

On Colab:  wsl ./colab_dev.sh run "python eval/scan_compare.py slides anim podcast"
"""

import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MEDIA_CACHE_DIR", str(ROOT / "eval" / "media"))
import media_source as ms  # noqa: E402
import video_pipeline as vp  # noqa: E402


def lines(timeline: list[dict]) -> set[str]:
    out = set()
    for s in timeline:
        for ln in (s.get("teks_layar") or "").split(" | "):
            k = re.sub(r"[\W_]+", "", ln.lower())
            if len(k) >= 6:
                out.add(k)
    return out


def recall(ref: set[str], got: set[str]) -> float:
    import difflib

    hit = sum(1 for r in ref if r in got or any(difflib.SequenceMatcher(None, r, g).ratio() >= 0.8 for g in got))
    return round(hit / max(1, len(ref)), 3)


videos = {v["name"]: v for v in json.loads((ROOT / "eval" / "videos.json").read_text())}
vp.preload_models()
for name in sys.argv[1:]:
    ref = lines(json.loads((ROOT / "eval" / "out" / f"{name}.json").read_text(encoding="utf-8"))["timeline"])
    path, _ = ms.get_media(videos[name]["url"], 720)
    proxy = ms.get_scan_proxy(videos[name]["url"], 240)
    for mode, kw in (("keyframe", {}), ("proxy", {"proxy_path": proxy})):
        os.environ["SCAN_MODE"] = "keyframe" if mode == "keyframe" else "full"
        t0 = time.perf_counter()
        r = vp.extract_visual_context(path, **kw)
        w = r["waktu"]
        print(json.dumps({"video": name, "mode": mode, "total_visual": round(time.perf_counter() - t0, 1), "scan_frame": w.get("scan_frame"),
                          "kandidat": w.get("kandidat_frame"), "adegan": len(r["kronologi_visual"]), "ocr_lines_ref": len(ref),
                          "ocr_recall_vs_full": recall(ref, lines(r["kronologi_visual"]))}), flush=True)
