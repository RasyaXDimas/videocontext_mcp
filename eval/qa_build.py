"""Build the payload variants an agent answers the QA set from (eval/qa/<name>.json).

Reads eval/out/<name>.json (a run_eval result) and writes eval/out/qa/<name>.<variant>.json:
  full     - everything as the MCP sends it today (whole transcript inside the timeline)
  ringkas  - condensed: chapters with MMR digest sentences + key quotes (condense.py)
  uniform  - baseline: sentences evenly spread in time, same token budget as ringkas
  awal     - baseline: the first sentences of the video, same token budget as ringkas
plus eval/out/qa/<name>.segments.json and .emb.npy for eval/qa_tool.py (drill-down variant).
Also scores chapter boundaries against the platform chapters when the video has them.

On Colab:  wsl ./colab_dev.sh run "python eval/qa_build.py podcast slides"
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import condense  # noqa: E402
import video_pipeline as vp  # noqa: E402
from utils import format_timestamp  # noqa: E402

OUT = ROOT / "eval" / "out" / "qa"


def segments_of(result: dict) -> list[dict]:
    if result.get("transkrip_lengkap"):
        return result["transkrip_lengkap"]
    text = " ".join(s.get("ucapan", "") for s in result["timeline"])  # older results: "[mm:ss] text" runs
    parts = re.findall(r"\[(\d\d:\d\d(?::\d\d)?)\]\s*([^\[]*)", text)
    secs = [sum(int(x) * 60**i for i, x in enumerate(reversed(t.split(":")))) for t, _ in parts]
    return [{"start": float(s), "end": float(secs[i + 1] if i + 1 < len(secs) else s + 5), "text": t.strip()} for i, (s, (_, t)) in enumerate(zip(secs, parts))]


def boundary_f1(pred: list[float], gold: list[float], tol: float) -> dict:
    pred, gold = [p for p in pred if p > 0], [g for g in gold if g > 0]
    hit_p = sum(any(abs(p - g) <= tol for g in gold) for p in pred)
    hit_g = sum(any(abs(p - g) <= tol for p in pred) for g in gold)
    prec, rec = hit_p / max(1, len(pred)), hit_g / max(1, len(gold))
    return {"tol_sec": tol, "precision": round(prec, 2), "recall": round(rec, 2), "f1": round(2 * prec * rec / max(1e-9, prec + rec), 2), "pred": len(pred), "gold": len(gold)}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    report = {}
    for name in sys.argv[1:]:
        result = json.loads((ROOT / "eval" / "out" / f"{name}.json").read_text(encoding="utf-8"))
        segs = segments_of(result)
        meta = result["metadata"]
        duration = float(meta.get("durasi_detik") or segs[-1]["end"])
        visual = vp._build_timeline([{k: v for k, v in s.items() if k != "ucapan"} for s in result["timeline"]], [])
        base = {k: result[k] for k in ("metadata", "audio_info") if k in result}

        cond = condense.condense(segs, duration, meta.get("bab"))
        notes = vp._agent_notes({"status": "ok"}, visual, condensed=True)
        speech_tokens = sum(len(x) for b in cond["bab"] for x in b["inti"]) / 4 + sum(len(x) for x in cond["kutipan_kunci"]) / 4

        sents = condense.sentences(segs)
        lines = [f"[{format_timestamp(s['start'])}] {s['text']}" for s in sents]

        def take(order: list[int]) -> list[str]:
            picked, spent = [], 0.0
            for i in order:
                if spent + len(lines[i]) / 4 > speech_tokens:
                    break
                picked.append(i)
                spent += len(lines[i]) / 4
            return [lines[i] for i in sorted(picked)]

        n = len(lines)
        step = max(1, round(n / max(1, speech_tokens / (sum(map(len, lines)) / 4 / n))))
        baseline_note = "Ucapan: hanya cuplikan kalimat asli bertimestamp (bukan transkrip lengkap)."
        variants = {
            "full": vp.agent_view(result) if "bab" not in result else {**base, "timeline": vp._build_timeline(visual, segs)},
            "ringkas": {**base, "catatan_untuk_agent": notes, "bab": cond["bab"], "timeline": visual, "kutipan_kunci": cond["kutipan_kunci"]},
            "uniform": {**base, "catatan_untuk_agent": [baseline_note], "cuplikan_ucapan": take(list(range(0, n, step)) + [i for i in range(n) if i % step]), "timeline": visual},
            "awal": {**base, "catatan_untuk_agent": [baseline_note], "cuplikan_ucapan": take(list(range(n))), "timeline": visual},
        }
        sizes = {}
        for v, payload in variants.items():
            payload.pop("waktu_proses_detik", None)
            text = json.dumps(payload, ensure_ascii=False, indent=1)
            (OUT / f"{name}.{v}.json").write_text(text, encoding="utf-8")
            sizes[v] = round(len(text) / 4)
        (OUT / f"{name}.segments.json").write_text(json.dumps(segs, ensure_ascii=False), encoding="utf-8")
        np.save(OUT / f"{name}.emb.npy", condense.embed([s["text"] for s in sents]))

        row = {"payload_tokens": sizes, "bab": len(cond["bab"]), "kutipan": len(cond["kutipan_kunci"])}
        if meta.get("bab"):
            emb = condense.embed([s["text"] for s in sents])
            cuts = condense.segment_chapters(emb, [s["start"] for s in sents], duration)
            pred, gold = [sents[c]["start"] for c in cuts], [float(c["detik"]) for c in meta["bab"]]
            row["bab_otomatis_vs_youtube"] = [boundary_f1(pred, gold, t) for t in (30, 60, 120)]
            row["bab_otomatis_mulai"] = [format_timestamp(p) for p in pred]
        report[name] = row
        print(name, json.dumps(row, ensure_ascii=False), flush=True)
    (OUT / "build_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
