"""Quick self-checks: `.venv/Scripts/python.exe test_pipeline_checks.py` (no video download)."""

import math

import video_pipeline as vp


class pytest_approx(float):
    def __eq__(self, other):
        return math.isclose(self, other)

cands = vp._text_language_candidates
assert cands("Gemini made a noise cancellation model six times more efficient on CPU. Real-time noise removal.") == ["en"]
assert set(cands("Ini adalah video tentang cara memasak nasi goreng yang enak di rumah")) == {"ms", "id"}  # audio decides
assert cands("fast-dpdfnet 84MB 2.8MB") == []  # too few words -> no guess

seg = lambda t, lp=-0.3: {"start": 0.0, "end": 2.0, "avg_logprob": lp, "text": t}
assert vp._transcript_score({"segments": [seg("a", -0.2), seg("b", -0.4)]}) == pytest_approx(-0.3)
assert vp._transcript_score({"segments": []}) == float("-inf")
assert vp._scaled_limit(15, 16, 60, 15.0) == 16      # short video keeps the floor
assert vp._scaled_limit(840, 16, 60, 15.0) == 56     # 14 min -> 1 scene / 15 s
assert vp._scaled_limit(7200, 16, 60, 15.0) == 60    # 2 h -> capped
# subtitles: vtt with YouTube-style rolling duplicates, and json3
import media_source as ms
vtt = """WEBVTT

00:00:01.000 --> 00:00:03.000
hello everyone

00:00:03.000 --> 00:00:05.500
hello everyone
<c>welcome back</c>
"""
assert [(s["start"], s["text"]) for s in ms.parse_subtitles(vtt, "vtt")] == [(1.0, "hello everyone"), (3.0, "welcome back")]
import json
j3 = json.dumps({"events": [{"tStartMs": 0, "dDurationMs": 1500, "segs": [{"utf8": "hi "}, {"utf8": "there"}]},
                            {"tStartMs": 1500, "segs": [{"utf8": "\n"}]}]})
assert ms.parse_subtitles(j3, "json3") == [{"start": 0.0, "end": 1.5, "text": "hi there"}]
assert ms.fetch_subtitles({"subtitles": {}, "automatic_captions": {"fr": [{"ext": "vtt", "url": "x"}]}}) is None  # translations ignored

# timeline: speech goes to the scene on screen when it starts
scenes = [{"detik": 0.0, "teks_layar": "A", "skor_teks": 1}, {"detik": 10.0, "teks_layar": "B", "skor_teks": 2}]
tl = vp._build_timeline(scenes, [{"start": 2.0, "text": "one"}, {"start": 10.0, "text": "two"}, {"start": 15.5, "text": "three"}])
assert tl[0]["ucapan"] == "[00:02] one" and tl[1]["ucapan"] == "[00:10] two [00:15] three"
assert "skor_teks" not in tl[0]
assert vp._build_timeline([], [{"start": 1.0, "text": "x"}])[0]["ucapan"] == "[00:01] x"
# result archive + video cache pruning (isolated temp dirs)
import os, tempfile, time as _t
from pathlib import Path
with tempfile.TemporaryDirectory() as d:
    os.environ["RESULT_STORE_DIR"] = os.path.join(d, "results")
    os.environ["MEDIA_CACHE_DIR"] = os.path.join(d, "media")
    assert ms.load_result("k") is None
    ms.save_result("k", {"timeline": [1]})
    assert ms.load_result("k") == {"timeline": [1]}
    ms._result_path("bad").write_text("{half", encoding="utf-8")
    assert ms.load_result("bad") is None  # corrupt -> re-analyze, never crash

    root = ms._cache_root()
    def entry(name, mb, age_min):
        p = root / name; p.mkdir()
        (p / "video_720.mp4").write_bytes(b"0" * int(mb * 2**20))
        old = _t.time() - age_min * 60
        os.utime(p, (old, old))
    entry("expired", 1, 120)                     # older than TTL -> gone
    entry("old", 3, 30); entry("new", 3, 1)      # 6 MB > 4 MB cap -> oldest goes
    os.environ["MEDIA_CACHE_MAX_MB"] = "4"
    ms.prune_video_cache()
    assert sorted(p.name for p in root.iterdir()) == ["new"]
    for k in ("RESULT_STORE_DIR", "MEDIA_CACHE_DIR", "MEDIA_CACHE_MAX_MB"):
        del os.environ[k]
# reliability: fillers repeating is normal; a looping sentence is a hallucination
S = lambda t: {"start": 0.0, "end": 1.0, "text": t}
talk = [S("Yeah."), S("Okay."), S("Yeah."), S("Okay."), S("We bet on scaling deep learning."), S("It worked.")]
assert not vp._looks_like_repetition_hallucination(talk)
loop = [S("thanks for watching the video")] * 4 + [S("real speech here now")]
assert vp._looks_like_repetition_hallucination(loop)
print("checks ok")
