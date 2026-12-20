"""Offline clustering tuning on dumped speaker embeddings (numpy only, runs on the PC).
    python eval/diarize_tune.py
"""

import itertools
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import condense  # noqa: E402


def acc(truth: np.ndarray, pred: np.ndarray) -> float:
    ok = (truth >= 0) & (pred >= 0)
    t, p = truth[ok], pred[ok]
    conf = np.zeros((t.max() + 1, p.max() + 1))
    np.add.at(conf, (t, p), 1)
    best = max(sum(conf[g, q] for g, q in zip(range(conf.shape[0]), perm)) for perm in itertools.permutations(range(conf.shape[1]), min(conf.shape)))
    return best / max(1, (truth >= 0).sum())


def run(d, case, **kw):
    return condense.label_windows(d[f"{case}_emb"], d[f"{case}_spans"], d[f"{case}_rms"], **kw)


def main() -> None:
    for m in ["wavlm-base-plus-sv", "spkrec-ecapa-voxceleb"]:
        d = np.load(ROOT / "eval" / "out" / f"diar_{m}.npz")
        if "wavlm" in m:
            continue
        for kw in [{"min_share": 0.05}]:
                for smooth in [0, 1]:
                    row = []
                    for c in ["syn2", "syn4"]:
                        lab = run(d, c, smooth=smooth, **kw)
                        row.append(f"{c} {acc(d[f'{c}_truth'], lab):.2f}/{len(set(lab[lab >= 0].tolist()))}")
                    for c in ["lecture", "ted", "id_podcast"]:
                        lab = run(d, c, smooth=smooth, **kw)
                        v = lab[lab >= 0]
                        row.append(f"{c} " + "/".join(str(round(100 * x / len(v))) for x in sorted(np.bincount(v), reverse=True)))
                    print(m[:6], kw, f"smooth={smooth}", " | ".join(row), flush=True)


if __name__ == "__main__":
    main()
