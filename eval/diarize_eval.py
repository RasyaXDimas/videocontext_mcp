"""Diarization check (Colab: loads WavLM).

1. Synthetic conversations with known speakers: turns of 1.5-12 s cut from single-speaker videos
   (kurz, grey, lecture, ted), 2 and 4 speakers. Score = share of time labelled with the right
   speaker under the best one-to-one label mapping, plus the number of speakers found.
2. Real videos: speaker count and talk shares (id_podcast has 3 people; lecture and ted have 1).

Audio: eval/out/aud/<name>.opus (16 kHz mono); segments: eval/out/<name>.json transkrip_lengkap.
    python eval/diarize_eval.py [threshold ...]
"""

import itertools
import json
import sys
from pathlib import Path

import numpy as np
from faster_whisper import decode_audio

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import condense  # noqa: E402

SR = 16000
AUD = ROOT / "eval" / "out" / "aud"


def accuracy(truth: list[tuple[float, float, int]], turns: list[tuple[float, float, str]], end: float) -> float:
    t = np.arange(0, end, 0.1)
    gt = np.full(len(t), -1)
    for a, b, k in truth:
        gt[(t >= a) & (t < b)] = k
    names = sorted({k for _, _, k in turns})
    pr = np.full(len(t), -1)
    for a, b, k in turns:
        pr[(t >= a) & (t < b)] = names.index(k)
    conf = np.zeros((max(gt) + 1, len(names)))
    for g, p in zip(gt, pr):
        if g >= 0 and p >= 0:
            conf[g, p] += 1
    best = 0.0
    for perm in itertools.permutations(range(conf.shape[1]), min(conf.shape)):
        best = max(best, sum(conf[g, p] for g, p in zip(range(conf.shape[0]), perm)))
    return best / max(1, (gt >= 0).sum())


def synthetic(voices: list[np.ndarray], minutes: float, rng: np.random.Generator):
    audio, truth, t, prev = [], [], 0.0, -1
    while t < minutes * 60:
        k = rng.choice([i for i in range(len(voices)) if i != prev])
        d = rng.uniform(1.5, 12.0)
        v = voices[k]
        a = rng.integers(60 * SR, len(v) - int(d * SR) - SR)
        audio.append(v[a : a + int(d * SR)])
        truth.append((t, t + d, int(k)))
        t, prev = t + d, k
    audio = np.concatenate(audio)
    # Whisper-like segments: ~27 s chunks, so most hold several speakers (no word times).
    segs = [{"start": s, "end": min(s + 27.0, t)} for s in np.arange(0, t, 27.0)]
    return audio, truth, segs, t


def main() -> None:
    thresholds = [float(x) for x in sys.argv[1:]] or [0.6, 0.65, 0.7, 0.75, 0.8, 0.85]
    voices = {n: decode_audio(str(AUD / f"{n}.opus"), sampling_rate=SR) for n in ["kurz", "grey", "lecture", "ted"]}
    rng = np.random.default_rng(0)
    cases = {
        "2 pembicara": synthetic([voices["ted"], voices["lecture"]], 10, rng),
        "4 pembicara": synthetic(list(voices.values()), 15, rng),
    }
    real = {}
    for n in ["id_podcast", "lecture", "ted"]:
        segs = json.loads((ROOT / "eval" / "out" / f"{n}.json").read_text(encoding="utf-8"))["transkrip_lengkap"]
        real[n] = (voices.get(n) if n in voices else decode_audio(str(AUD / f"{n}.opus"), sampling_rate=SR), segs)
    for thr in thresholds:
        row = {"threshold": thr}
        for name, (audio, truth, segs, end) in cases.items():
            turns = condense.diarize(audio, segs, threshold=thr)
            row[name] = {"akurasi": round(accuracy(truth, turns, end), 3), "jumlah": len({k for *_, k in turns})}
        for n, (audio, segs) in real.items():
            turns = condense.diarize(audio, segs, threshold=thr)
            talk: dict[str, float] = {}
            for a, b, k in turns:
                talk[k] = talk.get(k, 0.0) + b - a
            tot = sum(talk.values()) or 1
            row[n] = {k: round(100 * v / tot) for k, v in sorted(talk.items())}
        print(json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
