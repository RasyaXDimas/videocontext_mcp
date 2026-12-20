"""Score automatic chapter boundaries against the platform (YouTube) chapters. No models needed:
uses eval/out/qa/<name>.segments.json + .emb.npy written by eval/qa_build.py on Colab.

  python eval/chapter_eval.py podcast slides anim

Prints boundary F1 at +-30/60/120 s for condense.segment_chapters and for evenly spaced cuts
with the same count (the chance level to beat).
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import condense  # noqa: E402

QA = ROOT / "eval" / "out" / "qa"


def f1(pred: list[float], gold: list[float], tol: float) -> float:
    pred, gold = [p for p in pred if p > 0], [g for g in gold if g > 0]
    if not pred or not gold:
        return 0.0
    p = sum(any(abs(x - g) <= tol for g in gold) for x in pred) / len(pred)
    r = sum(any(abs(x - g) <= tol for x in pred) for g in gold) / len(gold)
    return 2 * p * r / (p + r) if p + r else 0.0


def main() -> None:
    rows = []
    for name in sys.argv[1:]:
        segs = json.loads((QA / f"{name}.segments.json").read_text(encoding="utf-8"))
        emb = np.load(QA / f"{name}.emb.npy")
        sents = condense.sentences(segs)
        assert len(sents) == len(emb), "segments/embeddings out of sync: rerun qa_build.py"
        meta = json.loads((ROOT / "eval" / "out" / f"{name}.json").read_text(encoding="utf-8"))["metadata"]
        gold = [float(c["detik"]) for c in meta.get("bab") or []]
        duration = float(meta["durasi_detik"])
        starts = [s["start"] for s in sents]
        cuts = condense.segment_chapters(emb, starts, duration)
        pred = [starts[c] for c in cuts]
        even = [duration * i / len(pred) for i in range(len(pred))]
        row = {"video": name, "pred": len(pred), "gold": len(gold)}
        for tol in (30, 60, 120):
            row[f"f1@{tol}"] = round(f1(pred, gold, tol), 2)
            row[f"rata@{tol}"] = round(f1(even, gold, tol), 2)
        rows.append(row)
        print(json.dumps(row))
    for tol in (30, 60, 120):
        print(f"mean f1@{tol}: {np.mean([r[f'f1@{tol}'] for r in rows]):.2f}  (evenly spaced: {np.mean([r[f'rata@{tol}'] for r in rows]):.2f})")


if __name__ == "__main__":
    main()
