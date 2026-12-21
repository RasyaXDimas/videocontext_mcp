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

# OCR text recurring on most scenes (logo/watermark) is dropped once; repeated words collapse
cleaned, rec = vp._strip_recurring_text(["FCB | Hello", "FCB", "fcb | beko beko beko", "FCB | World", "Title"])
assert rec == ["FCB"] and cleaned == ["Hello", "", "beko", "World", "Title"], (cleaned, rec)
assert vp._strip_recurring_text(["FCB", "FCB"])[1] == []  # too few scenes to call anything recurring
# detail frames: never blank, prefer faces/text/sharpness, spread in time
sc = lambda ts, blank=False, sharp=100.0, faces=0.0, text=0.0: {"ts": ts, "blank": blank, "sharp": sharp, "faces": faces, "text_chars": text}
scenes = [sc(0, blank=True), sc(10, faces=0.05), sc(11, faces=0.05), sc(50, text=40), sc(90, sharp=10), sc(100, blank=True)]
assert vp._pick_detail_frames(scenes, 2, 100) == [1, 3]
# contact sheet: blank scenes skipped, one sheet per 16 tiles, labelled with the time range
import numpy as np
fr = lambda: np.full((360, 640, 3), 128, np.uint8)
sheets = vp._contact_sheets([{**sc(t, blank=(t == 0)), "frame": fr()} for t in range(0, 20)], cols=4, per_sheet=16, thumb_w=128, quality=70)
assert [s["waktu"] for s in sheets] == ["00:01-00:10", "00:11-00:19"] and sheets[0]["jenis"] == "contact_sheet"

# captions: Florence boilerplate trimmed; near-identical OCR words in a line collapse
assert vp._tidy_caption("The image shows a man on a field. The background is slightly blurred, giving it depth.") == "A man on a field."
assert vp._strip_recurring_text(["NIKE.COM/FCB NIKE.COU/FCB NIKE.COM/FC8 beko"])[0] == ["NIKE.COM/FCB beko"]
assert vp._similar("A man in front of an elephant in a zoo", "a man standing in front of an elephant in a zoo", 0.6)

# condense: sentence merge, MMR diversity, TextTiling boundary, budget; fake embedder (no model)
import numpy as np
import condense as cd
segs = [{"start": 0, "end": 1, "text": "Hello there,"}, {"start": 1, "end": 2, "text": "my friend."}, {"start": 9, "end": 10, "text": "New idea"}]
assert [u["text"] for u in cd.sentences(segs)] == ["Hello there, my friend.", "New idea"]
e = np.array([[1, 0], [0.99, 0.14], [0, 1]], dtype=float)
assert cd.mmr(e, np.array([1.0, 0.99, 0.5]), 2, lam=0.5) == [0, 2]  # skips the near-duplicate
topic = lambda t: np.array([1.0, 0, 0]) if "gpu" in t else np.array([0, 1.0, 0])
cd.embed = lambda texts, query=False, batch=64: np.array([topic(t) + 0.01 * (i % 3) for i, t in enumerate(texts)])
long = [{"start": i * 30.0, "end": i * 30.0 + 29, "text": (f"gpu fact number {i}." if i < 40 else f"chip talk point {i} here.")} for i in range(80)]
assert cd.segment_chapters(cd.embed([s["text"] for s in long]), [s["start"] for s in long], 2400) == [0, 40]
out = cd.condense(long, 2400, budget_tokens=400)
assert [b["mulai"] for b in out["bab"]] == [0.0, 1200.0] and sum(len(x) for b in out["bab"] for x in b["inti"]) / 4 < 450
yt = cd.condense(long, 2400, platform_chapters=[{"detik": 0, "judul": "A"}, {"detik": 600, "judul": "B"}], budget_tokens=400)
assert [b.get("judul") for b in yt["bab"]] == ["A", "B"]
# Diarization logic (no model): two well-separated voices are found, and a segment is cut where
# the speaker changes, using word times.
import numpy as _np
_rng = _np.random.default_rng(1)
_a, _b = _np.eye(8)[0], _np.eye(8)[1]
_emb = _np.stack([v + 0.1 * _rng.standard_normal(8) for v in [_a] * 30 + [_b] * 10])
_emb /= _np.linalg.norm(_emb, axis=1, keepdims=True)
_lab = cd.label_windows(_emb, _np.array([(i, i + 2.0) for i in range(40)]))
assert list(_lab[:30]) == [0] * 30 and list(_lab[30:]) == [1] * 10, _lab
_seg = [{"start": 0.0, "end": 6.0, "text": "halo apa kabar baik", "words": [(0.0, 1.0, " halo"), (1.0, 2.0, " apa"), (2.0, 3.0, " kabar"), (4.0, 5.0, " baik")]}]
_out = cd.split_by_speaker(_seg, [(0.0, 3.5, "S1"), (3.5, 6.0, "S2")])
assert [(o["text"], o["pembicara"], o["start"]) for o in _out] == [("halo apa kabar", "S1", 0.0), ("baik", "S2", 4.0)], _out
assert "words" not in _out[0]
print("checks ok")

# video recap: scenes and transcript land in the right chapter, text is escaped
import report
res = {"metadata": {"judul": "T <x>", "durasi_detik": 130, "url": "https://e.x/v"},
       "timeline": [{"waktu": "00:00", "detik": 0.0, "teks_layar": "Slide A"}, {"waktu": "01:10", "detik": 70.0, "deskripsi_visual": "a man"}],
       "gambar_adegan": [{"detik": 0.0, "base64": "data:image/jpeg;base64,AA"}, {"detik": 70.0, "base64": "data:image/jpeg;base64,BB"}],
       "transkrip_lengkap": [{"start": 5, "end": 8, "text": "halo </script>"}, {"start": 75, "end": 80, "text": "dua", "pembicara": "S2"}]}
page = report.build(res, [{"mulai": 0, "judul": "Pembuka", "ringkasan": "r1"}, {"mulai": 60, "inti": ["[01:15] dua"]}])
bab1, bab2 = page.split('id="bab2"')
assert "T &lt;x&gt;" in page and page.count("<button data-i=") == 2 and 'href="#bab2"' in page
assert "base64,AA" in bab1 and "base64,BB" in bab2 and "halo &lt;/script&gt;" in bab1 and ">S2</b>dua" in bab2
assert page.count("</script>") == 2 and "Akhir video · 02:10" in page
print("report ok")

segs = [{"start": float(i), "end": i + 1.0, "text": f"kalimat nomor {i} " + "x" * 40} for i in range(100)]
page1 = cd.transcript_range(segs, 0, 100, max_chars=600)
nxt = float(page1.rsplit("start_sec=", 1)[1].rstrip("]"))
page2 = cd.transcript_range(segs, nxt, 100, max_chars=600)
assert len(page1) < 700 and f"nomor {int(nxt) - 1} " in page1 and f"nomor {int(nxt)} " in page2.split("\n")[0]
assert cd.transcript_range(segs, 0, 3).count("\n") == 2  # short range: no cut marker
lx = cd.lexical([{"text": "Dokter Tirta lulus 2012"}, {"text": "dia dokter juga"}], "kapan Tirta lulus?")
assert lx[0] > lx[1] and lx[1] == 0
print("range/lexical ok")

# local files: path / file:// / one-video folder accepted, the rest refused with a useful error
import os, tempfile
from pathlib import Path
import numpy as np
_tmp = Path(tempfile.mkdtemp())
(_tmp / "a.mp4").write_bytes(b"x")
(_tmp / "a.srt").write_text("1\n00:00:01,000 --> 00:00:02,500\nhalo dunia\n", encoding="utf-8")
assert ms.normalize_source("https://youtu.be/x") == "https://youtu.be/x"
assert ms.normalize_source(str(_tmp / "a.mp4")) == str((_tmp / "a.mp4").resolve())
assert ms.normalize_source((_tmp / "a.mp4").resolve().as_uri()) == str((_tmp / "a.mp4").resolve())
assert ms.normalize_source(str(_tmp)) == str((_tmp / "a.mp4").resolve())  # folder with one video
(_tmp / "b.mkv").write_bytes(b"x")
for bad, why in ((str(_tmp), "a.mp4, b.mkv"), ("a.mp4", "absolute"), (str(_tmp / "a.srt"), "supported")):
    try:
        ms.normalize_source(bad)
        raise AssertionError(bad)
    except ValueError as e:
        assert why in str(e), e
os.environ["VIDEOCTX_HTTP_MODE"] = "1"  # HTTP mode: no local files unless LOCAL_VIDEO_DIRS allows them
try:
    ms.normalize_source(str(_tmp / "a.mp4")); raise AssertionError("http mode")
except ValueError:
    pass
os.environ["LOCAL_VIDEO_DIRS"] = str(_tmp)
assert ms.normalize_source(str(_tmp / "a.mp4")).endswith("a.mp4")
del os.environ["VIDEOCTX_HTTP_MODE"], os.environ["LOCAL_VIDEO_DIRS"]
assert ms.local_subtitles(str(_tmp / "a.mp4"))["segments"] == [{"start": 1.0, "end": 2.5, "text": "halo dunia"}]
assert ms.get_media(str(_tmp / "a.mp4"), 720)[1]["title"] == "a.mp4"

# token budget: images go first, then speech is shortened, then scenes thinned
from utils import frame_to_compressed_base64 as _b64
_img = lambda kind, t: {"jenis": kind, "waktu": f"00:{t:02d}", "detik": float(t), "base64": _b64(np.zeros((432, 768, 3), np.uint8), max_width=0)}
_view = {"catatan_untuk_agent": [], "timeline": [{"detik": float(t), "gambar_terlampir": t == 5, "ucapan": "kata " * 80} for t in range(20)]}
_imgs = [_img("contact_sheet", 0), _img("frame", 5)]
v, im = vp.fit_to_budget(_view, _imgs, 100000)
assert len(im) == 2 and v["anggaran_token"]["dipangkas"] == []
v, im = vp.fit_to_budget(_view, _imgs, 3700)
assert [i["jenis"] for i in im] == ["contact_sheet"] and not v["timeline"][5]["gambar_terlampir"], v["anggaran_token"]
assert len(v["timeline"]) == 20 and v["anggaran_token"]["perkiraan"] <= 3700 and _view["timeline"][5]["gambar_terlampir"]
v, im = vp.fit_to_budget(_view, _imgs, 600)
assert im == [] and len(v["timeline"]) < 20 and v["timeline"][0]["ucapan"].endswith("...") and v["catatan_untuk_agent"]
print("local/budget ok")
