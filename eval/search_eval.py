"""Retrieval check for search_transcript: does a top-k passage land near the QA gold evidence?

  python eval/search_eval.py [weights...]   (default 0 0.05 0.1 0.2; needs eval/out/qa from qa_build.py)

For each QA question (eval/out/qa/<name>.questions.json, gold second in ans/<name>.full.json "detik_bukti")
it runs condense.search with SEARCH_LEXICAL_WEIGHT=w and counts a hit when any returned line starts within
TOL seconds of the gold. Query embeddings load multilingual-e5-small: run on Colab.
"""

import json
import os
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import condense  # noqa: E402

QA = ROOT / "eval" / "out" / "qa"
TOL = 45
TS = re.compile(r"^\[(\d+(?::\d\d){1,2})\]", re.M)


def secs(ts: str) -> int:
    return sum(int(v) * 60**k for k, v in enumerate(reversed(ts.split(":"))))


weights = [float(w) for w in sys.argv[1:]] or [0, 0.05, 0.1, 0.2]
rows = {}
for qf in sorted(QA.glob("*.questions.json")):
    name = qf.name.split(".")[0]
    gold = {a["id"]: a.get("detik_bukti") for a in json.loads((QA / "ans" / f"{name}.full.json").read_text(encoding="utf-8"))}
    sents = condense.sentences(json.loads((QA / f"{name}.segments.json").read_text(encoding="utf-8")))
    emb = np.load(QA / f"{name}.emb.npy")
    qs = [q for q in json.loads(qf.read_text(encoding="utf-8")) if gold.get(q["id"]) is not None]
    for w in weights:
        os.environ["SEARCH_LEXICAL_WEIGHT"] = str(w)
        hits1 = hits = 0
        for q in qs:
            found = [[secs(t) for t in TS.findall(p)] for p in condense.search(sents, emb, q["q"], 6)]
            near = [any(abs(t - gold[q["id"]]) <= TOL for t in p) for p in found]
            hits += any(near)
            hits1 += bool(near and near[0])
        rows.setdefault(name, {})[w] = f"{hits}/{len(qs)} (top1 {hits1})"
print("hit@6 within", TOL, "s, by lexical weight")
for name, r in rows.items():
    print(name, r)
