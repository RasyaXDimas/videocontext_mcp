"""Speaker-embedding dump for offline diarization tuning (Colab: loads the speaker model).

Writes eval/out/diar_<model>.npz with, per case, window spans, embeddings, window RMS and (for
synthetic cases) the true speaker of each window. Clustering is then tuned on the PC with numpy
only (eval/diarize_tune.py).
    python eval/diarize_embed.py MODEL [MODEL ...]
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
from faster_whisper import decode_audio

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
import condense  # noqa: E402
from diarize_eval import AUD, SR, synthetic  # noqa: E402


def main() -> None:
    voices = {n: decode_audio(str(AUD / f"{n}.opus"), sampling_rate=SR) for n in ["kurz", "grey", "lecture", "ted", "id_podcast"]}
    rng = np.random.default_rng(0)
    cases = {
        "syn2": synthetic([voices["ted"], voices["lecture"]], 10, rng),
        "syn4": synthetic([voices[n] for n in ["kurz", "grey", "lecture", "ted"]], 15, rng),
    }
    real = {n: json.loads((ROOT / "eval" / "out" / f"{n}.json").read_text(encoding="utf-8"))["transkrip_lengkap"] for n in ["id_podcast", "lecture", "ted"]}
    for model in sys.argv[1:]:
        out = {}
        for name, audio, segs, truth in [(k, a, s, t) for k, (a, t, s, _) in cases.items()] + [(n, voices[n], s, None) for n, s in real.items()]:
            spans = condense.speaker_windows(segs)
            clips = [audio[int(a * SR) : int(b * SR)] for a, b in spans]
            clips = [c if len(c) >= SR // 2 else np.pad(c, (0, SR // 2 - len(c))) for c in clips]
            t0 = time.perf_counter()
            emb = condense.speaker_embeddings(clips, SR, name=model)
            print(model, name, len(spans), f"{time.perf_counter() - t0:.1f}s", flush=True)
            out[f"{name}_spans"] = np.array(spans)
            out[f"{name}_emb"] = emb
            out[f"{name}_rms"] = np.array([float(np.sqrt(np.mean(c**2))) for c in clips])
            if truth is not None:
                mids = (out[f"{name}_spans"][:, 0] + out[f"{name}_spans"][:, 1]) / 2
                out[f"{name}_truth"] = np.array([next((k for a, b, k in truth if a <= m < b), -1) for m in mids])
                out[f"{name}_turns"] = np.array(truth)
        np.savez_compressed(ROOT / "eval" / "out" / f"diar_{model.split('/')[-1]}.npz", **out)


if __name__ == "__main__":
    main()
