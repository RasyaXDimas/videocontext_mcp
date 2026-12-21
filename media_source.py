"""Video source: yt-dlp download with a short-lived disk cache, platform subtitles, and metadata."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse
from urllib.request import url2pathname

import yt_dlp

from utils import clean_text, validate_video_url

VIDEO_EXTENSIONS = (".mp4", ".webm", ".mkv", ".mov", ".avi")
LOCAL_VIDEO_EXTENSIONS = VIDEO_EXTENSIONS + (".m4v", ".flv", ".wmv", ".mpg", ".mpeg", ".ts", ".3gp")
# Only what the pipeline reads; the full yt-dlp info (all formats/caption languages) is huge.
_INFO_KEYS = (
    "title", "description", "uploader", "channel", "uploader_id", "extractor_key", "extractor",
    "duration", "upload_date", "tags", "categories", "view_count", "chapters", "language",
)
_SUB_EXTS = ("json3", "vtt", "srt")

_url_locks: dict[str, threading.Lock] = {}
_url_locks_guard = threading.Lock()


def _cache_root() -> Path:
    root = Path(os.getenv("MEDIA_CACHE_DIR") or Path(tempfile.gettempdir()) / "video_ctx_cache")
    root.mkdir(parents=True, exist_ok=True)
    return root


def _ttl_sec() -> float:
    try:
        return float(os.getenv("MEDIA_CACHE_TTL_MIN", "60")) * 60
    except ValueError:
        return 3600.0


def _dir_size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def prune_video_cache() -> None:
    """Delete videos unused for MEDIA_CACHE_TTL_MIN, then oldest-first until under MEDIA_CACHE_MAX_MB.

    Entries currently being downloaded/opened are skipped. Analysis results are archived
    separately (load_result/save_result), so deleting a video never loses agent context.
    """
    root = _cache_root()
    try:
        max_bytes = float(os.getenv("MEDIA_CACHE_MAX_MB", "2048")) * 2**20
    except ValueError:
        max_bytes = 2048 * 2**20
    entries = sorted((e for e in root.iterdir() if e.is_dir()), key=lambda e: e.stat().st_mtime)
    sizes = {e: _dir_size(e) for e in entries}
    total = sum(sizes.values())
    cutoff = time.time() - _ttl_sec()
    for entry in entries:  # oldest first
        if entry.stat().st_mtime >= cutoff and total <= max_bytes:
            break
        lock = _lock_for(entry.name)
        if lock.acquire(blocking=False):
            try:
                shutil.rmtree(entry, ignore_errors=True)
                total -= sizes[entry]
            finally:
                lock.release()


def _start_janitor() -> None:
    """Prune once now (leftovers from a previous run) and every 10 minutes in the background."""
    global _janitor_started
    with _url_locks_guard:
        if _janitor_started:
            return
        _janitor_started = True

    def loop() -> None:
        while True:
            try:
                prune_video_cache()
            except Exception:
                pass  # never let cleanup kill the server
            time.sleep(600)

    threading.Thread(target=loop, name="video-cache-janitor", daemon=True).start()


_janitor_started = False


def _lock_for(name: str) -> threading.Lock:
    with _url_locks_guard:
        return _url_locks.setdefault(name, threading.Lock())


def _cached_video(entry: Path, min_height: int) -> Path | None:
    """Smallest cached download whose requested height is >= min_height."""
    best: tuple[int, Path] | None = None
    for p in entry.glob("video_*.*"):
        m = re.fullmatch(r"video_(\d+)", p.stem)
        if m and p.suffix.lower() in VIDEO_EXTENSIONS and p.stat().st_size > 0:
            h = int(m.group(1))
            if h >= min_height and (best is None or h < best[0]):
                best = (h, p)
    return best[1] if best else None


def _prune_info(info: dict[str, Any]) -> dict[str, Any]:
    slim = {k: info[k] for k in _INFO_KEYS if info.get(k) not in (None, "", [])}

    def tracks(d: dict[str, Any] | None, keep) -> dict[str, list[dict[str, str]]]:
        out = {}
        for lang, fmts in (d or {}).items():
            if lang == "live_chat" or not keep(lang):
                continue
            usable = [{"ext": f["ext"], "url": f["url"]} for f in fmts if f.get("ext") in _SUB_EXTS and f.get("url")]
            if usable:
                out[lang] = usable
        return out

    orig = info.get("language")
    slim["subtitles"] = tracks(info.get("subtitles"), lambda _l: True)
    # Auto captions list ~150 machine translations; keep only the original-language ASR tracks.
    slim["automatic_captions"] = tracks(
        info.get("automatic_captions"), lambda l: l.endswith("-orig") or l == orig or l == "en"
    )
    return slim


def _download(url: str, fmt: str, outtmpl: Path) -> dict[str, Any]:
    opts: dict[str, Any] = {
        "format": fmt,
        "outtmpl": str(outtmpl),
        "merge_output_format": "mp4",
        "overwrites": True,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
    }
    cookies = (os.getenv("YTDLP_COOKIES_FILE") or "").strip()
    if cookies and os.path.exists(cookies):
        opts["cookiefile"] = cookies
    with yt_dlp.YoutubeDL(opts) as ydl:
        return ydl.extract_info(url, download=True) or {}


def get_scan_proxy(url: str, height: int = 240) -> str | None:
    """Low-res, video-only copy for scene scanning (decoding 720p is the slowest step of a long
    video; a 240p stream decodes ~9x faster). None when the platform has no such stream."""
    entry = _cache_root() / hashlib.sha1(url.encode("utf-8")).hexdigest()[:16]
    with _lock_for(entry.name):
        entry.mkdir(exist_ok=True)
        found = [p for p in entry.glob(f"proxy_{height}.*") if p.stat().st_size > 0]
        if not found:
            try:
                _download(url, f"bestvideo[height<={height}][vcodec^=av01]/bestvideo[height<={height}]", entry / f"proxy_{height}.%(ext)s")
            except Exception:
                return None
            found = [p for p in entry.glob(f"proxy_{height}.*") if p.stat().st_size > 0 and p.suffix != ".part"]
        return str(found[0]) if found else None


def _local_allowed(path: Path) -> bool:
    """LOCAL_VIDEO_DIRS (os.pathsep list) limits local files to those folders. Unset: any file in
    stdio mode (the server runs as the user), none in HTTP mode (anyone who can reach the port
    would otherwise read the server's disk)."""
    roots = [Path(p).expanduser().resolve() for p in (os.getenv("LOCAL_VIDEO_DIRS") or "").split(os.pathsep) if p.strip()]
    if not roots:
        return os.getenv("VIDEOCTX_HTTP_MODE") != "1"
    return any(path == r or r in path.parents for r in roots)


def normalize_source(src: str) -> str:
    """An http(s) URL as is, or a local video file as its absolute path. A local folder holding
    one video means that video; with several, the error lists them so the agent can pick one."""
    cleaned = (src or "").strip().strip('"')
    if re.match(r"^https?://", cleaned, re.I):
        return validate_video_url(cleaned)
    if cleaned.lower().startswith("file://"):
        cleaned = url2pathname(urlparse(cleaned).path)
    path = Path(cleaned).expanduser()
    if not cleaned or not path.is_absolute() or not path.exists():
        raise ValueError(f"Not a video URL or an existing absolute file path: {src!r}")
    path = path.resolve()
    if not _local_allowed(path):
        raise ValueError(f"Local file outside LOCAL_VIDEO_DIRS (or local files are off in HTTP mode): {src!r}")
    if path.is_dir():
        videos = sorted(p for p in path.iterdir() if p.suffix.lower() in LOCAL_VIDEO_EXTENSIONS)
        if len(videos) != 1:
            names = ", ".join(p.name for p in videos[:30]) or "none"
            raise ValueError(f"Folder has {len(videos)} videos; pass one file path. Videos: {names}")
        path = videos[0]
    if path.suffix.lower() not in LOCAL_VIDEO_EXTENSIONS:
        raise ValueError(f"Not a supported video file ({', '.join(LOCAL_VIDEO_EXTENSIONS)}): {src!r}")
    return str(path)


def is_local(source: str) -> bool:
    return not re.match(r"^https?://", source, re.I)


def local_subtitles(path: str) -> dict[str, Any] | None:
    """A .srt/.vtt next to the video with the same name (e.g. talk.mp4 + talk.srt), used like
    manual platform subtitles so Whisper is skipped."""
    for ext in ("srt", "vtt"):
        sub = Path(path).with_suffix("." + ext)
        if sub.exists():
            segments = parse_subtitles(sub.read_text(encoding="utf-8", errors="replace"), ext)
            if segments:
                return {"segments": segments, "kind": "manual", "lang": None}
    return None


def get_media(url: str, min_height: int) -> tuple[str, dict[str, Any]]:
    """Return (video_path, slim_info), downloading only if no cached copy is tall enough.

    The cache is shared by analyze_video_url and extract_video_frames, so the follow-up frame
    call an agent usually makes right after an analysis does not download the video again.
    A local file (from normalize_source) is used in place.
    """
    if is_local(url):
        return url, {"title": Path(url).name, "extractor_key": "file", "_dari_cache": True}
    _start_janitor()
    entry = _cache_root() / hashlib.sha1(url.encode("utf-8")).hexdigest()[:16]
    with _lock_for(entry.name):
        entry.mkdir(exist_ok=True)
        info_path = entry / "info.json"
        cached = _cached_video(entry, min_height)
        if cached and info_path.exists():
            os.utime(entry)  # keep alive while in use
            return str(cached), {**json.loads(info_path.read_text(encoding="utf-8")), "_dari_cache": True}

        info = _download(
            url,
            f"bestvideo[height<={min_height}][ext=mp4]+bestaudio[ext=m4a]/"
            f"bestvideo[height<={min_height}]+bestaudio/best[height<={min_height}]/best",
            entry / f"video_{min_height}.%(ext)s",
        )

        video = _cached_video(entry, min_height)
        if video is None:
            raise RuntimeError(f"yt-dlp failed to download the video file from URL: {url}")
        slim = _prune_info(info)
        info_path.write_text(json.dumps(slim, ensure_ascii=False), encoding="utf-8")
        return str(video), {**slim, "_dari_cache": False}


def _keyframe_at_or_before(path: str, sec: float) -> float:
    import av

    with av.open(path) as c:
        vs = c.streams.video[0]
        origin = float(vs.start_time * vs.time_base) if vs.start_time else 0.0
        c.seek(int((sec + origin) / vs.time_base), stream=vs, backward=True, any_frame=False)
        for frame in c.decode(vs):
            return max(0.0, min(sec, float(frame.pts * vs.time_base) - origin))
    return 0.0


def cut_clip(path: str, start: float, end: float) -> tuple[str, float]:
    """(clip path, clip start) for [start, end) of `path`, cached next to the downloads.

    A stream copy (no re-encode: ~instant, where re-encoding 2 min of 720p took 52 s on 2 vCPUs)
    must begin on a keyframe, so the clip starts at the keyframe at or before `start`, usually
    0-5 s earlier; callers shift times by the returned start. Re-encodes only if the copy fails."""
    import subprocess

    st = os.stat(path)
    begin = _keyframe_at_or_before(path, start)
    key = hashlib.sha1(f"{path}|{st.st_size}|{st.st_mtime}|{begin:.3f}|{end:.2f}".encode("utf-8")).hexdigest()[:16]
    root = _cache_root() / "clips"
    root.mkdir(exist_ok=True)
    copied, exact = root / f"{key}{Path(path).suffix.lower() or '.mp4'}", root / f"{key}.exact.mp4"

    def ffmpeg(at: float, out: Path, codec: list[str]) -> None:
        tmp = out.with_name("part_" + out.name)
        subprocess.run(
            ["ffmpeg", "-nostdin", "-y", "-v", "error", "-ss", f"{at:.3f}", "-i", path, "-t", f"{end - at:.3f}",
             "-map", "0:v:0", "-map", "0:a:0?", *codec, str(tmp)],
            check=True, capture_output=True,
        )
        os.replace(tmp, out)

    with _lock_for("clip" + key):
        for out, at in ((exact, start), (copied, begin)):
            if out.exists() and out.stat().st_size > 0:
                return str(out), at
        try:  # +1 ms: -ss snaps to the keyframe at or before it, so land just past `begin`, not before it
            ffmpeg(begin + 0.001, copied, ["-c", "copy", "-avoid_negative_ts", "make_zero"])
            return str(copied), begin
        except subprocess.CalledProcessError:  # odd container/codec: exact re-encode instead
            ffmpeg(start, exact, ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-c:a", "aac"])
            return str(exact), start


def _ts(h: str | None, m: str, s: str, ms: str) -> float:
    return int(h or 0) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000


def parse_subtitles(raw: str, ext: str) -> list[dict[str, Any]]:
    """Parse json3 / vtt / srt into [{start, end, text}], collapsing YouTube's rolling duplicates."""
    out: list[dict[str, Any]] = []
    if ext == "json3":
        for ev in json.loads(raw).get("events", []):
            text = clean_text("".join(s.get("utf8", "") for s in ev.get("segs") or []))
            if text:
                start = ev.get("tStartMs", 0) / 1000
                out.append({"start": start, "end": start + ev.get("dDurationMs", 0) / 1000, "text": text})
        return out

    cue = re.compile(
        r"(?:(\d+):)?(\d{2}):(\d{2})[.,](\d{3})\s*-->\s*(?:(\d+):)?(\d{2}):(\d{2})[.,](\d{3})"
    )
    prev = ""
    for block in re.split(r"\n\s*\n", raw.replace("\r", "")):
        lines = block.strip().split("\n")
        for i, line in enumerate(lines):
            m = cue.search(line)
            if not m:
                continue
            text = clean_text(re.sub(r"<[^>]+>", " ", " ".join(lines[i + 1:])))
            if text.startswith(prev) and prev:  # rolling auto-captions repeat the previous line
                text = text[len(prev):].strip()
            if text:
                g = m.groups()
                out.append({"start": _ts(*g[:4]), "end": _ts(*g[4:]), "text": text})
                prev = clean_text(re.sub(r"<[^>]+>", " ", lines[-1]))
            break
    return out


def fetch_subtitles(
    info: dict[str, Any], language: str | None = None, task: str = "transcribe"
) -> dict[str, Any] | None:
    """Platform subtitles in the video's own language: manual first, then original-language ASR.

    Returns {"segments", "kind": "manual"|"auto", "lang"} or None (caller falls back to Whisper).
    Machine-translated caption tracks are never used.
    """
    if os.getenv("USE_PLATFORM_SUBTITLES", "1").strip() == "0":
        return None
    manual = info.get("subtitles") or {}
    auto = info.get("automatic_captions") or {}
    orig = info.get("language")

    if task == "translate":  # output must be English
        wants = [("manual", "en"), ("auto", "en-orig")] + ([("auto", "en")] if orig == "en" else [])
    else:
        want_langs = [lang for lang in (language, orig) if lang]
        wants = [("manual", lang) for lang in want_langs]
        if not want_langs and len(manual) == 1:
            wants.append(("manual", next(iter(manual))))
        wants += [("auto", f"{lang}-orig") for lang in want_langs]
        wants += [("auto", k) for k in auto if k.endswith("-orig")]
        # An auto track in the spoken language is the original ASR, not a translation.
        wants += [("auto", lang) for lang in want_langs]

    for kind, lang in wants:
        tracks = (manual if kind == "manual" else auto).get(lang)
        if not tracks:
            continue
        track = sorted(tracks, key=lambda t: _SUB_EXTS.index(t["ext"]))[0]
        try:
            with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True}) as ydl:
                raw = ydl.urlopen(track["url"]).read().decode("utf-8", errors="replace")
                if raw.lstrip().startswith("#EXTM3U"):
                    # HLS subtitle playlist (X/Twitter): fetch and join the .vtt parts it lists.
                    parts = [ln.strip() for ln in raw.splitlines() if ln.strip() and not ln.startswith("#")]
                    raw = "\n\n".join(
                        ydl.urlopen(urljoin(track["url"], part)).read().decode("utf-8", errors="replace")
                        for part in parts
                    )
            segments = parse_subtitles(raw, track["ext"])
        except Exception:
            continue
        if segments:
            return {"segments": segments, "kind": kind, "lang": lang.removesuffix("-orig")}
    return None


def source_metadata(info: dict[str, Any]) -> dict[str, Any]:
    """Agent-facing source metadata: title, description, uploader, date, tags, chapters, links."""
    if not info:
        return {}
    raw_desc = str(info.get("description") or "")
    urls: list[str] = []
    for u in re.findall(r"https?://[^\s<>\"')]+", raw_desc):
        u = u.rstrip(".,;:!?")
        if u and u not in urls:
            urls.append(u)
    date = str(info.get("upload_date") or "")
    fields: dict[str, Any] = {
        "judul": clean_text(info.get("title")),
        "deskripsi_sumber": clean_text(raw_desc)[:1000],
        "uploader": clean_text(info.get("uploader") or info.get("channel") or info.get("uploader_id")),
        "platform": clean_text(info.get("extractor_key") or info.get("extractor")),
        "tanggal_unggah": f"{date[:4]}-{date[4:6]}-{date[6:]}" if len(date) == 8 else "",
        "jumlah_tayang": info.get("view_count"),
        "tag": (info.get("tags") or [])[:15],
        "kategori": info.get("categories") or [],
        "bab": [
            {"detik": round(float(c.get("start_time", 0)), 1), "judul": clean_text(c.get("title"))}
            for c in info.get("chapters") or []
        ],
        "tautan_dalam_deskripsi": urls[:10],
    }
    return {k: v for k, v in fields.items() if v not in (None, "", [])}


def _result_path(key: str) -> Path:
    root = Path(os.getenv("RESULT_STORE_DIR") or Path(__file__).with_name(".cache") / "results")
    root.mkdir(parents=True, exist_ok=True)
    return root / f"{hashlib.sha1(key.encode('utf-8')).hexdigest()[:20]}.json"


def load_result(key: str) -> dict[str, Any] | None:
    """Archived analysis result for key (URL + params), or None."""
    path = _result_path(key)
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    except (OSError, ValueError):
        return None  # corrupt/partial file: re-analyze


def save_result(key: str, result: dict[str, Any]) -> None:
    """Archive a result permanently (atomic write so a crash never leaves a half file)."""
    path = _result_path(key)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)
