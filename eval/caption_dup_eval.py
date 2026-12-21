"""Does skipping near-duplicate frames before captioning (CAPTION_DUP_DIFF) keep the same visual descriptions?

  python eval/caption_dup_eval.py NAME... [--diffs 0,6]    (videos from eval/videos.json, cached in eval/media)

Per video and threshold: caption calls, caption seconds, and kept deskripsi_visual. "covered" = share of the
descriptions kept with skipping off (diff 0) that still have a similar description (Jaccard >= 0.6, the
pipeline's own dedup test) within 30 s when skipping is on.
"""

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MEDIA_CACHE_DIR", str(ROOT / "eval" / "media"))
os.environ.setdefault("MEDIA_CACHE_TTL_MIN", "100000")
os.environ.setdefault("MEDIA_CACHE_MAX_MB", "30000")
os.environ.setdefault("RESULT_STORE_DIR", str(ROOT / "eval" / "out" / "archive"))
os.environ.setdefault("WHISPER_MODEL", "small")
import video_pipeline as vp  # noqa: E402

args = sys.argv[1:]
diffs = [0.0, 6.0]
if "--diffs" in args:
    i = args.index("--diffs")
    diffs = [float(x) for x in args[i + 1].split(",")]
    del args[i : i + 2]
urls = {v["name"]: v["url"] for v in json.loads((ROOT / "eval" / "videos.json").read_text(encoding="utf-8"))}
report = {}
for name in args:
    runs = {}
    for d in diffs:
        os.environ["CAPTION_DUP_DIFF"] = str(d)
        r = vp.analyze_video_url(urls[name], refresh=True)
        t = r.get("waktu_proses_detik", {}).get("visual", {})
        desc = [(s["detik"], s["deskripsi_visual"]) for s in r["timeline"] if s.get("deskripsi_visual")]
        runs[d] = {"caption_calls": t.get("jumlah_caption"), "caption_sec": t.get("caption"), "scenes": len(r["timeline"]), "descriptions": desc}
    base = runs[diffs[0]]["descriptions"]
    for d in diffs[1:]:
        other = runs[d]["descriptions"]
        ok = sum(any(abs(t - t2) <= 30 and vp._similar(c, c2, 0.6) for t2, c2 in other) for t, c in base)
        runs[d]["covered"] = f"{ok}/{len(base)}"
    report[name] = runs
    print(name, {d: {k: v for k, v in x.items() if k != "descriptions"} for d, x in runs.items()}, flush=True)
(ROOT / "eval" / "out" / "caption_dup.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
