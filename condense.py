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
) -> dict[str, Any] | None:
    """{"bab": [...], "kutipan_kunci": [...]} within ~budget_tokens of transcript text, or None
    when there is too little speech to condense."""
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
        cuts = segment_chapters(emb, starts, duration)
    bounds = list(zip(cuts, cuts[1:] + [len(sents)]))

    def line(i: int) -> str:
        return _line(sents[i])

    quote_budget = budget // 6
    digest_budget = budget - quote_budget
    chapters, used = [], []
    for a, b in bounds:
        idx = list(range(a, b))
        span = (sents[b - 1]["end"] - starts[a]) / duration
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
    lines = [_line(s) for s in segments if start <= s["start"] < end]
    text = "\n".join(lines)
    return text if len(text) <= max_chars else text[:max_chars] + "\n[... dipotong; perkecil rentang waktu]"


def search(sents: list[dict[str, Any]], emb: np.ndarray, query: str, top_k: int = 6) -> list[str]:
    """Top-k passages (sentence + its neighbours) of `sentences(...)` with embeddings `emb`."""
    if not sents:
        return []
    scores = emb @ embed([query], query=True)[0]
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


_SPK: tuple[Any, Any, str] | None = None


def diarize(audio: np.ndarray, segments: list[dict[str, Any]], sr: int = 16000, threshold: float | None = None) -> list[str]:
    """Speaker label ("S1", "S2", ... by talk time) for each segment.

    WavLM x-vectors (microsoft/wavlm-base-plus-sv: public, no HF token) per segment, then greedy
    clustering against running centroids; clusters under 3% of talk time join the nearest big one.
    ponytail: one embedding per transcript segment, so a segment where two people speak gets one label.
    """
    global _SPK
    import torch
    from transformers import AutoFeatureExtractor, WavLMForXVector

    with _EMBED_LOCK:
        if _SPK is None:
            name = os.getenv("DIARIZE_MODEL", "microsoft/wavlm-base-plus-sv")
            device = "cuda" if torch.cuda.is_available() else "cpu"
            _SPK = (AutoFeatureExtractor.from_pretrained(name), WavLMForXVector.from_pretrained(name).to(device).eval(), device)
    fe, model, device = _SPK
    clips = []
    for s in segments:
        a, b = int(s["start"] * sr), int(min(s["end"], s["start"] + 10) * sr)
        clip = audio[a:b]
        clips.append(clip if len(clip) >= sr // 2 else np.pad(clip, (0, sr // 2 - len(clip))))
    embs = []
    for i in range(0, len(clips), 32):
        inp = fe(clips[i : i + 32], sampling_rate=sr, padding=True, return_attention_mask=True, return_tensors="pt").to(device)
        with torch.inference_mode():
            e = model(**inp).embeddings
        embs.append(torch.nn.functional.normalize(e, dim=-1).float().cpu().numpy())
    emb = np.concatenate(embs) if embs else np.zeros((0, 512))
    thr = threshold if threshold is not None else float(os.getenv("DIARIZE_THRESHOLD", "0.8"))
    sums: list[np.ndarray] = []
    label = []
    for e in emb:
        sims = [float(e @ (c / np.linalg.norm(c))) for c in sums]
        k = int(np.argmax(sims)) if sims and max(sims) >= thr else len(sums)
        if k == len(sums):
            sums.append(e.copy())
        else:
            sums[k] += e
        label.append(k)
    talk = np.zeros(len(sums))
    for k, s in zip(label, segments):
        talk[k] += s["end"] - s["start"]
    big = [k for k in range(len(sums)) if talk[k] >= 0.03 * talk.sum()] or [int(np.argmax(talk))]
    cent = {k: sums[k] / np.linalg.norm(sums[k]) for k in big}
    final = [k if k in cent else max(big, key=lambda b: float(emb[i] @ cent[b])) for i, k in enumerate(label)]
    order = sorted(big, key=lambda k: -sum(s["end"] - s["start"] for f, s in zip(final, segments) if f == k))
    return [f"S{order.index(k) + 1}" for k in final]
