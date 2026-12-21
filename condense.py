"""Condense a long transcript for an agent: chapters, extractive digest sentences, key quotes.

Extractive on purpose (the agent does the abstraction): every sentence returned is verbatim with
its timestamp. Chapters come from the platform (YouTube chapters) when present, otherwise from
embedding-based TextTiling (Hearst 1997; Solbiati et al. 2021). Sentences are picked with MMR
(Carbonell & Goldstein 1998) so they cover each chapter instead of repeating its main point.
"""

from __future__ import annotations

import os
import re
import threading
from typing import Any

import numpy as np

from utils import format_timestamp

_EMBED_LOCK = threading.Lock()
_EMBEDDER: tuple[Any, Any, str] | None = None


def _embedder() -> tuple[Any, Any, str]:
    global _EMBEDDER
    with _EMBED_LOCK:
        if _EMBEDDER is None:
            import torch
            from transformers import AutoModel, AutoTokenizer

            name = os.getenv("CONDENSE_EMBED_MODEL", "intfloat/multilingual-e5-small")
            device = "cuda" if torch.cuda.is_available() else "cpu"
            _EMBEDDER = (AutoTokenizer.from_pretrained(name), AutoModel.from_pretrained(name).to(device).eval(), device)
        return _EMBEDDER


def embed(texts: list[str], query: bool = False, batch: int = 64) -> np.ndarray:
    """L2-normalised multilingual-e5 embeddings (mean pooling), shape (n, d)."""
    import torch

    tok, model, device = _embedder()
    prefix = "query: " if query else "passage: "
    out = []
    for i in range(0, len(texts), batch):
        enc = tok([prefix + t for t in texts[i : i + batch]], padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
        with torch.inference_mode():
            hidden = model(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        vec = (hidden * mask).sum(1) / mask.sum(1)
        out.append(torch.nn.functional.normalize(vec, dim=-1).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 384), dtype=np.float32)


def sentences(segments: list[dict[str, Any]], max_words: int = 45, max_gap: float = 2.0) -> list[dict[str, Any]]:
    """Merge subtitle/Whisper fragments into sentence-sized units with start/end times."""
    units: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    for seg in segments:
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        if cur and (seg["start"] - cur["end"] > max_gap or len(cur["text"].split()) >= max_words or seg.get("pembicara") != cur.get("pembicara")):
            units.append(cur)
            cur = None
        if cur is None:
            cur = {"start": float(seg["start"]), "end": float(seg.get("end", seg["start"])), "text": text}
            if seg.get("pembicara"):
                cur["pembicara"] = seg["pembicara"]
        else:
            cur["text"] += " " + text
            cur["end"] = float(seg.get("end", seg["start"]))
        if re.search(r"[.!?…][\"')\]]?$", text):
            units.append(cur)
            cur = None
    if cur:
        units.append(cur)
    return units


def _tokens(text: str) -> int:
    return max(1, round(len(text) / 4))


def mmr(emb: np.ndarray, relevance: np.ndarray, k: int, lam: float = 0.7, picked: list[int] | None = None) -> list[int]:
    """Maximal marginal relevance: high relevance, low similarity to what is already picked."""
    chosen = list(picked or [])
    out: list[int] = []
    cand = [i for i in range(len(emb)) if i not in chosen]
    while cand and len(out) < k:
        if chosen:
            redundancy = (emb[cand] @ emb[chosen].T).max(axis=1)
        else:
            redundancy = np.zeros(len(cand))
        score = lam * relevance[cand] - (1 - lam) * redundancy
        best = cand[int(np.argmax(score))]
        out.append(best)
        chosen.append(best)
        cand.remove(best)
    return out


def segment_chapters(emb: np.ndarray, starts: list[float], duration: float, window_sec: float = 60.0, min_sec: float = 60.0, strictness: float = 0.5) -> list[int]:
    """TextTiling on embeddings: sentence indices where a new chapter starts (always includes 0).

    At each sentence, compare the mean embedding of the speech in the `window_sec` before it with
    the `window_sec` after it; a topic shift is a local dip in that similarity. Depth = how far
    the dip falls below the highest similarity within 2 windows on each side (Hearst 1997).
    Cuts: local maxima of depth above mean + strictness * std of those maxima, deepest first,
    at least `min_sec` apart. The count follows the content, not the duration.
    Tuned on 3 videos against their YouTube chapters (eval/chapter_eval.py): F1@60s 0.45 -> 0.61.
    """
    st = np.asarray(starts, dtype=float)
    n = len(emb)
    sims = np.full(n, np.nan)
    for i in range(1, n):
        lo, hi = np.searchsorted(st, st[i] - window_sec), np.searchsorted(st, st[i] + window_sec)
        if i - lo >= 2 and hi - i >= 2:
            left, right = emb[lo:i].mean(0), emb[i:hi].mean(0)
            sims[i] = float(left @ right / (np.linalg.norm(left) * np.linalg.norm(right) + 1e-9))
    if np.isnan(sims).all():
        return [0]
    filled = np.where(np.isnan(sims), np.nanmax(sims), sims)
    depth = np.zeros(n)
    for i in np.flatnonzero(~np.isnan(sims)):
        lo, hi = np.searchsorted(st, st[i] - 2 * window_sec), np.searchsorted(st, st[i] + 2 * window_sec)
        depth[i] = (filled[lo : i + 1].max() - filled[i]) + (filled[i:hi].max() - filled[i])
    peaks = [i for i in range(1, n - 1) if depth[i] > 0 and depth[i] >= depth[i - 1] and depth[i] >= depth[i + 1]]
    if not peaks:
        return [0]
    threshold = np.mean(depth[peaks]) + strictness * np.std(depth[peaks])
    cuts = [0]
    for i in sorted(peaks, key=lambda j: -depth[j]):
        if depth[i] < threshold:
            break
        if st[i] >= min_sec and duration - st[i] >= min_sec and all(abs(st[i] - st[c]) >= min_sec for c in cuts):
            cuts.append(i)
    return sorted(cuts)


def condense(
    segments: list[dict[str, Any]],
    duration: float,
    platform_chapters: list[dict[str, Any]] | None = None,
    budget_tokens: int | None = None,
    origin: float = 0.0,
) -> dict[str, Any] | None:
    """{"bab": [...], "kutipan_kunci": [...]} within ~budget_tokens of transcript text, or None
    when there is too little speech to condense. `origin` is where the analyzed range starts
    (0 for a whole video); `duration` is where it ends."""
    sents = sentences(segments)
    if len(sents) < 8:
        return None
    budget = budget_tokens or int(os.getenv("CONDENSE_TOKENS", "4000"))
    texts = [s["text"] for s in sents]
    starts = [s["start"] for s in sents]
    emb = embed(texts)
    duration = max(duration, sents[-1]["end"])

    titles: dict[int, str] = {}
    if platform_chapters and len(platform_chapters) >= 2:
        cuts = []
        for ch in platform_chapters:
            i = next((j for j, s in enumerate(starts) if s >= float(ch["detik"]) - 1), None)
            if i is not None and i not in cuts:
                cuts.append(i)
                titles[i] = ch.get("judul", "")
        cuts = sorted(set([0] + cuts))
    else:
        cuts = segment_chapters(emb, [s - origin for s in starts], duration - origin)
    bounds = list(zip(cuts, cuts[1:] + [len(sents)]))

    def line(i: int) -> str:
        return _line(sents[i])

    quote_budget = budget // 6
    digest_budget = budget - quote_budget
    chapters, used = [], []
    for a, b in bounds:
        idx = list(range(a, b))
        span = (sents[b - 1]["end"] - starts[a]) / max(1.0, duration - origin)
        share = max(2 * 60, int(digest_budget * span))  # tokens for this chapter, >= ~2 sentences
        centroid = emb[a:b].mean(0)
        relevance = emb[a:b] @ centroid
        picked, spent = [], 0
        for j in mmr(emb[a:b], relevance, k=b - a):
            if spent + _tokens(texts[a + j]) > share and picked:
                break
            picked.append(a + j)
            spent += _tokens(texts[a + j])
        used += picked
        chapter = {"waktu": f"{format_timestamp(starts[a])}-{format_timestamp(sents[b - 1]['end'])}", "mulai": round(starts[a], 1)}
        if titles.get(a):
            chapter["judul"] = titles[a]
        chapter["inti"] = [line(i) for i in sorted(picked)]
        chapters.append(chapter)

    # Key quotes: specific, self-contained sentences across the whole video, not already in a digest.
    chapter_of = np.zeros(len(sents), dtype=int)
    for c, (a, b) in enumerate(bounds):
        chapter_of[a:b] = c
    words = np.array([len(t.split()) for t in texts])
    specific = np.array([1.0 if re.search(r"\d", t) else 0.0 for t in texts])
    relevance = (emb @ emb.mean(0)) * 0.5 + 0.3 * np.clip(words / 30, 0, 1) + 0.2 * specific
    relevance[(words < 8) | (words > 60)] = -1
    relevance[used] = -1
    quotes, spent = [], 0
    for i in mmr(emb, relevance, k=40, lam=0.6, picked=used):
        if relevance[i] < 0 or spent + _tokens(texts[i]) > quote_budget:
            continue
        quotes.append(i)
        spent += _tokens(texts[i])
    return {"bab": chapters, "kutipan_kunci": [line(i) for i in sorted(quotes)]}


def _line(s: dict[str, Any]) -> str:
    who = f" {s['pembicara']}:" if s.get("pembicara") else ""
    return f"[{format_timestamp(s['start'])}]{who} {s['text']}"


def transcript_range(segments: list[dict[str, Any]], start: float, end: float, max_chars: int = 24000) -> str:
    picked = [s for s in segments if start <= s["start"] < end]
    out, size = [], 0
    for s in picked:
        line = _line(s)
        if out and size + len(line) > max_chars:
            # Cut on a line, and say exactly where to resume, so the agent can page instead of guessing.
            return "\n".join(out) + f"\n[... dipotong; lanjutkan dengan start_sec={s['start']:.1f}]"
        out.append(line)
        size += len(line) + 1
    return "\n".join(out)


_WORD = re.compile(r"\w{3,}|\d+")


def lexical(sents: list[dict[str, Any]], query: str) -> np.ndarray:
    """Share of the query's words found in each sentence: catches exact names and numbers that a
    small embedding model blurs."""
    q = set(_WORD.findall(query.lower()))
    if not q:
        return np.zeros(len(sents))
    return np.array([len(q & set(_WORD.findall(s["text"].lower()))) / len(q) for s in sents])


def search(sents: list[dict[str, Any]], emb: np.ndarray, query: str, top_k: int = 6) -> list[str]:
    """Top-k passages (sentence + its neighbours) of `sentences(...)` with embeddings `emb`."""
    if not sents:
        return []
    scores = emb @ embed([query], query=True)[0] + float(os.getenv("SEARCH_LEXICAL_WEIGHT", "0.1")) * lexical(sents, query)
    hits: list[str] = []
    taken: set[int] = set()
    for i in np.argsort(-scores):
        if len(hits) >= top_k:
            break
        if i in taken:
            continue
        lo, hi = max(0, i - 1), min(len(sents), i + 2)
        taken.update(range(lo, hi))
        hits.append("\n".join(_line(s) for s in sents[lo:hi]))
    return hits


_SPK: dict[str, Any] = {}


def _speaker_model(name: str):
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    with _EMBED_LOCK:
        if name not in _SPK:
            if "ecapa" in name:
                from speechbrain.inference.speaker import EncoderClassifier

                _SPK[name] = (None, EncoderClassifier.from_hparams(source=name, run_opts={"device": device}), device)
            else:
                from transformers import AutoFeatureExtractor, WavLMForXVector

                _SPK[name] = (AutoFeatureExtractor.from_pretrained(name), WavLMForXVector.from_pretrained(name).to(device).eval(), device)
    return _SPK[name]


def speaker_embeddings(clips: list[np.ndarray], sr: int = 16000, name: str | None = None) -> np.ndarray:
    import torch

    name = name or os.getenv("DIARIZE_MODEL", "speechbrain/spkrec-ecapa-voxceleb")
    fe, model, device = _speaker_model(name)
    out = []
    for i in range(0, len(clips), 64):
        batch = clips[i : i + 64]
        with torch.inference_mode():
            if fe is None:  # speechbrain: zero-pad, relative lengths
                n = max(len(c) for c in batch)
                wav = torch.tensor(np.stack([np.pad(c, (0, n - len(c))) for c in batch]), dtype=torch.float32, device=device)
                lens = torch.tensor([len(c) / n for c in batch], device=device)
                e = model.encode_batch(wav, lens).squeeze(1)
            else:
                inp = fe(batch, sampling_rate=sr, padding=True, return_attention_mask=True, return_tensors="pt").to(device)
                e = model(**inp).embeddings
        out.append(torch.nn.functional.normalize(e, dim=-1).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 192), np.float32)


def speaker_windows(segments: list[dict[str, Any]], win: float = 2.0, hop: float = 1.0) -> list[tuple[float, float]]:
    spans: list[tuple[float, float]] = []
    for s in segments:
        t, end = float(s["start"]), float(s["end"])
        while True:
            spans.append((t, min(t + win, end)))
            if t + win >= end:
                break
            t += hop
    return spans


def _kmeans(x: np.ndarray, k: int, seed: int = 0, restarts: int = 5, iters: int = 30) -> np.ndarray:
    rng = np.random.default_rng(seed)
    best, best_lab = np.inf, np.zeros(len(x), int)
    for _ in range(restarts):
        cent = [x[rng.integers(len(x))]]
        for _ in range(1, k):  # k-means++
            d2 = np.min(((x[:, None] - np.array(cent)[None]) ** 2).sum(-1), axis=1)
            cent.append(x[rng.choice(len(x), p=d2 / d2.sum())] if d2.sum() > 0 else x[rng.integers(len(x))])
        cent = np.array(cent)
        for _ in range(iters):
            lab = np.argmin(((x[:, None] - cent[None]) ** 2).sum(-1), axis=1)
            new = np.array([x[lab == j].mean(0) if (lab == j).any() else cent[j] for j in range(k)])
            if np.allclose(new, cent):
                break
            cent = new
        inertia = ((x - cent[lab]) ** 2).sum()
        if inertia < best:
            best, best_lab = inertia, lab
    return best_lab


def spectral_speakers(emb: np.ndarray, max_speakers: int = 8, p_max: float = 0.25) -> np.ndarray:
    """Spectral clustering with the speaker count from the eigengap, p-pruned affinity chosen by
    NME (Park et al., 2019, "Auto-tuning spectral clustering for speaker diarization using
    normalized maximum eigengap"): no threshold to tune per model or per recording."""
    n = len(emb)
    if n < 4:
        return np.zeros(n, int)
    aff = emb @ emb.T
    np.fill_diagonal(aff, 0)
    order = np.argsort(-aff, axis=1)
    best = None
    for p in np.unique(np.linspace(max(2, n // 100), max(3, int(n * p_max)), 10).astype(int)):  # 10 eigh calls
        a = np.zeros_like(aff)
        np.put_along_axis(a, order[:, :p], 1.0, axis=1)
        a = (a + a.T) / 2
        lap = np.diag(a.sum(1)) - a
        ev, vec = np.linalg.eigh(lap)
        gaps = np.diff(ev[: max_speakers + 1])
        g = gaps.max() / max(ev[-1], 1e-9)
        if best is None or p / n / max(g, 1e-9) < best[0]:
            best = (p / n / max(g, 1e-9), int(np.argmax(gaps)) + 1, vec)
    _, k, vec = best
    return np.zeros(n, int) if k == 1 else _kmeans(vec[:, :k], k)


def label_windows(emb: np.ndarray, spans: np.ndarray, rms: np.ndarray | None = None, smooth: int = 0,
                  sample: int = 600, min_share: float = 0.05) -> np.ndarray:
    """Speaker id per window, 0 = most windows. Quiet windows (pauses) and, for long audio, windows
    outside an even sample are left out of clustering and take their nearest speaker centroid.
    smooth=1 averages each embedding with its touching neighbours first (tested: worse, off by default)."""
    emb = np.asarray(emb, np.float32)
    spans = np.asarray(spans)
    if smooth and len(emb) > 2:
        touch = spans[1:, 0] <= spans[:-1, 1]
        e = emb.copy()
        e[1:] += np.where(touch[:, None], emb[:-1], 0)
        e[:-1] += np.where(touch[:, None], emb[1:], 0)
        emb = e / np.linalg.norm(e, axis=1, keepdims=True)
    voiced = np.ones(len(emb), bool) if rms is None else np.asarray(rms) >= 0.25 * np.median(rms)
    idx = np.flatnonzero(voiced)
    # ponytail: clustering sees an even sample (eigh is O(n^3); 600 vs 2000 gave the same labels on
    # every eval case); a speaker under ~1/sample of the talk time can be missed.
    if len(idx) > sample:
        idx = idx[np.linspace(0, len(idx) - 1, sample).astype(int)]
    sub = spectral_speakers(emb[idx])
    counts = np.bincount(sub)
    keep = [k for k in range(len(counts)) if counts[k] >= min_share * len(sub)] or [int(np.argmax(counts))]
    cent = np.stack([emb[idx][sub == k].mean(0) for k in keep])  # tiny clusters (laughter, noise) fold away
    lab = np.argmax(emb @ cent.T, axis=1)
    order = np.argsort(-np.bincount(lab, minlength=len(cent)))
    return np.argsort(order)[lab]


def diarize(audio: np.ndarray, segments: list[dict[str, Any]], sr: int = 16000, win: float = 2.0, hop: float = 1.0) -> list[tuple[float, float, str]]:
    """Speaker turns [(start, end, "S1"), ...] over the transcript's speech, S1 = most talk.

    ECAPA-TDNN x-vectors (speechbrain/spkrec-ecapa-voxceleb: public, no HF token) on `win`-second
    windows every `hop` seconds inside each segment, then label_windows (spectral clustering, speaker
    count from the eigengap). eval/diarize_tune.py: 2 / 4 synthetic speakers 94% / 90% of time right
    with the right count; 3-person Indonesian podcast -> 3; single-speaker lecture -> 1.
    ponytail: one voice per window; overlapping speech goes to whichever voice dominates, and loud
    audience laughter can form its own "speaker" (TED talk: 13%).
    """
    spans = speaker_windows(segments, win, hop)
    clips = [audio[int(a * sr) : int(b * sr)] for a, b in spans]
    clips = [c if len(c) >= sr // 2 else np.pad(c, (0, sr // 2 - len(c))) for c in clips]
    rms = np.array([float(np.sqrt(np.mean(c.astype(np.float32) ** 2))) for c in clips])
    lab = label_windows(speaker_embeddings(clips, sr), np.array(spans), rms)
    turns: list[list] = []
    for (a, b), k in zip(spans, lab):
        mid = (a + b) / 2
        lo, hi = max(a, mid - hop / 2), (min(b, mid + hop / 2) if b - a >= win else b)
        if turns and turns[-1][2] == k and lo - turns[-1][1] <= hop:
            turns[-1][1] = max(turns[-1][1], hi)
        else:
            turns.append([lo, hi, int(k)])
    return [(a, b, f"S{k + 1}") for a, b, k in turns]


def _speaker_at(turns: list[tuple[float, float, str]], t0: float, t1: float) -> str:
    best, label = -1.0, turns[0][2] if turns else ""
    for a, b, k in turns:
        if a > t1 + 1:
            break
        ov = min(b, t1) - max(a, t0)
        gap = -abs((a + b) / 2 - (t0 + t1) / 2) / 1e3  # no overlap: nearest turn wins
        score = ov if ov > 0 else gap
        if score > best:
            best, label = score, k
    return label


def split_by_speaker(segments: list[dict[str, Any]], turns: list[tuple[float, float, str]]) -> list[dict[str, Any]]:
    """Give each segment a "pembicara" label; with word times, cut it where the speaker changes.
    Drops the internal "words" field."""
    out = []
    for seg in segments:
        base = {k: v for k, v in seg.items() if k != "words"}
        words = seg.get("words")
        if not words:
            out.append({**base, "pembicara": _speaker_at(turns, seg["start"], seg["end"])})
            continue
        cur: dict[str, Any] | None = None
        for ws, we, w in words:
            k = _speaker_at(turns, ws, we)
            if cur and cur["pembicara"] == k:
                cur["end"], cur["text"] = we, cur["text"] + w
            else:
                if cur:
                    out.append(cur)
                cur = {**base, "start": ws, "end": we, "text": w, "pembicara": k}
        if cur:
            out.append(cur)
    for s in out:
        s["text"] = s["text"].strip()
    return [s for s in out if s["text"]]
