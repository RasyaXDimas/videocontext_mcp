"""Video ingestion, OpenCV scene detection, OCR + Florence-2 captioning, and Whisper transcription pipeline."""

from __future__ import annotations

import bisect
import difflib
import hashlib
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
import os
import re
import threading
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import torch
from dotenv import load_dotenv
from PIL import Image

from media_source import (
    cut_clip, fetch_subtitles, get_media, get_scan_proxy, is_local, load_result, local_subtitles,
    normalize_source, save_result, source_metadata,
)
from utils import (
    clean_text,
    format_timestamp,
    frame_to_compressed_base64,
    get_device,
)

load_dotenv(Path(__file__).with_name(".env"))

def _env_str(key: str, default: str) -> str:
    value = os.getenv(key)
    return value.strip() if value and value.strip() else default


def _env_int(key: str, default: int) -> int:
    value = os.getenv(key)
    if value and value.strip():
        try:
            return int(value.strip())
        except ValueError:
            return default
    return default


def _env_float(key: str, default: float) -> float:
    value = os.getenv(key)
    if value and value.strip():
        try:
            return float(value.strip())
        except ValueError:
            return default
    return default


class ModelCache:
    """Thread-safe lazy cache for the caption, OCR and Whisper models."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._captioner: tuple[Any, Any, str] | None = None
        self._whisper_models: dict[tuple[str, str], Any] = {}
        self._ocr_reader: Any = None

    def get_ocr(self) -> Any:
        """Load and cache RapidOCR: PP-OCRv6 small on GPU via torch, else PP-OCRv4 mobile on CPU.

        Benchmarked on slide/chart frames: 27/27 tokens vs EasyOCR 19/27, ~300 ms/frame and
        ~230 MB VRAM on GPU; ~1.6 s/frame on CPU.
        """
        with self._lock:
            if self._ocr_reader is None:
                from rapidocr import EngineType, ModelType, OCRVersion, RapidOCR

                if get_device() == "cuda":
                    params = {
                        "Det.engine_type": EngineType.TORCH,
                        "Cls.engine_type": EngineType.TORCH,
                        "Rec.engine_type": EngineType.TORCH,
                        "EngineConfig.torch.use_cuda": True,
                    }
                else:
                    params = {
                        "Det.ocr_version": OCRVersion.PPOCRV4,
                        "Rec.ocr_version": OCRVersion.PPOCRV4,
                        "Det.model_type": ModelType.MOBILE,
                        "Rec.model_type": ModelType.MOBILE,
                        # onnxruntime's default (all threads) thrashes on hybrid P/E-core CPUs.
                        "EngineConfig.onnxruntime.intra_op_num_threads": _env_int("OCR_CPU_THREADS", 6),
                    }
                self._ocr_reader = RapidOCR(params=params)
            return self._ocr_reader

    def get_captioner(self) -> tuple[Any, Any, str]:
        """Load and cache Florence-2 (processor, model, device) for scene captions."""
        device = get_device()
        with self._lock:
            if self._captioner is None:
                from transformers import AutoProcessor, Florence2ForConditionalGeneration

                model_id = _env_str("CAPTION_MODEL", "florence-community/Florence-2-base")
                dtype = torch.float16 if device == "cuda" else torch.float32
                model = Florence2ForConditionalGeneration.from_pretrained(model_id, dtype=dtype).to(device).eval()
                self._captioner = (AutoProcessor.from_pretrained(model_id), model, device)
            return self._captioner

    def get_whisper(self, model_name: str | None = None) -> Any:
        """Load and cache a faster-whisper (CTranslate2) model: ~2-4x faster than openai-whisper."""
        chosen_name = model_name or _env_str("WHISPER_MODEL", "base")
        device = get_device()
        cache_key = (chosen_name, device)
        with self._lock:
            if cache_key not in self._whisper_models:
                if device == "cuda" and hasattr(os, "add_dll_directory"):
                    # ctranslate2 needs CUDA 12 cuBLAS + cuDNN 9; the torch cu12 wheel ships them.
                    os.add_dll_directory(os.path.join(os.path.dirname(torch.__file__), "lib"))
                from faster_whisper import WhisperModel

                self._whisper_models[cache_key] = WhisperModel(
                    chosen_name,
                    device=device,
                    compute_type=_env_str("WHISPER_COMPUTE_TYPE", "float16" if device == "cuda" else "int8"),
                    cpu_threads=_env_int("WHISPER_CPU_THREADS", 0),  # 0 = CTranslate2 default
                )
            return self._whisper_models[cache_key]


_MODEL_CACHE = ModelCache()


def _tick(t: dict[str, Any], key: str, start: float) -> None:
    """Accumulate elapsed seconds since `start` into t[key] (for waktu_proses_detik)."""
    t[key] = round(t.get(key, 0.0) + time.perf_counter() - start, 2)
_SAME_TEXT = "(sama dengan adegan sebelumnya)"


def preload_models(whisper_model_name: str | None = None) -> dict[str, str]:
    """Warm up the caption, OCR and Whisper models in memory."""
    chosen_whisper = whisper_model_name or _env_str("WHISPER_MODEL", "base")
    _MODEL_CACHE.get_captioner()
    _MODEL_CACHE.get_whisper(chosen_whisper)
    _MODEL_CACHE.get_ocr()
    return {
        "device": get_device(),
        "caption_model": _env_str("CAPTION_MODEL", "florence-community/Florence-2-base"),
        "whisper_model": chosen_whisper,
    }


def _caption_frames(frames_bgr: list[np.ndarray], batch: int = 8) -> list[str]:
    """English captions for BGR frames with Florence-2 (CAPTION_TASK, default <DETAILED_CAPTION>)."""
    processor, model, device = _MODEL_CACHE.get_captioner()
    task = _env_str("CAPTION_TASK", "<DETAILED_CAPTION>")
    captions: list[str] = []
    for i in range(0, len(frames_bgr), batch):
        images = [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)) for f in frames_bgr[i : i + batch]]
        inputs = processor(text=[task] * len(images), images=images, return_tensors="pt").to(device, model.dtype)
        with torch.inference_mode():
            ids = model.generate(**inputs, max_new_tokens=128, num_beams=3)
        for raw, image in zip(processor.batch_decode(ids, skip_special_tokens=False), images):
            raw = raw.replace("<pad>", "")  # batch padding leaks into the decoded text
            parsed = processor.post_process_generation(raw, task=task, image_size=image.size)
            captions.append(_tidy_caption(parsed.get(task, "")))
    return captions


def _tidy_caption(text: str) -> str:
    """Drop Florence boilerplate that costs tokens and says nothing ("The image shows",
    sentences about blur/background mood)."""
    text = re.sub(r"^\s*(The image (shows|is|depicts)|This image (shows|is))\s+", "", clean_text(text), flags=re.I)
    sentences = [x for x in re.split(r"(?<=[.!?])\s+", text) if x and not re.search(r"\bblur", x, re.I)]
    text = " ".join(sentences)
    return text[:1].upper() + text[1:]


def _similar(a: str, b: str, threshold: float) -> bool:
    """Word-set overlap (Jaccard) between two captions."""
    wa, wb = set(re.findall(r"\w+", a.lower())), set(re.findall(r"\w+", b.lower()))
    return bool(wa and wb) and len(wa & wb) / len(wa | wb) >= threshold


def _strip_recurring_text(texts: list[str], min_share: float = 0.5, min_scenes: int = 4) -> tuple[list[str], list[str]]:
    """Remove OCR lines that recur on most scenes (logos, watermarks, slide footers) and collapse
    words repeated in a row ("beko beko beko"). Returns (cleaned texts, recurring lines)."""

    def key(line: str) -> str:
        return re.sub(r"[\W_]+", "", line.lower())

    split = [[ln for ln in t.split(" | ") if ln] if t else [] for t in texts]
    recurring: dict[str, str] = {}
    if len(texts) >= min_scenes:
        counts: dict[str, int] = {}
        for lines in split:
            for k in {key(ln) for ln in lines if key(ln)}:
                counts[k] = counts.get(k, 0) + 1
        recurring = {k: "" for k, c in counts.items() if c >= min_share * len(texts)}
    cleaned = []
    for lines in split:
        kept = []
        for ln in lines:
            if key(ln) in recurring:
                recurring[key(ln)] = recurring[key(ln)] or ln
                continue
            words: list[str] = []
            for w in ln.split():  # "NIKE.COM/FCB NIKE.COU/FCB NIKE.COM/FC8" -> first only
                if not any(difflib.SequenceMatcher(None, w.lower(), k.lower()).ratio() >= 0.75 for k in words):
                    words.append(w)
            kept.append(" ".join(words))
        cleaned.append(" | ".join(kept))
    return cleaned, [v for v in recurring.values() if v]


_YUNET_URL = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
_YUNET_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
_FACES: Any = None


def _face_detector() -> Any:
    """OpenCV YuNet face detector (232 KB, downloaded once, checksum-pinned); False if unavailable."""
    global _FACES
    if _FACES is None:
        try:
            path = Path(__file__).with_name(".cache") / "face_detection_yunet_2023mar.onnx"
            if not path.exists():
                import hashlib
                import urllib.request

                data = urllib.request.urlopen(_YUNET_URL, timeout=30).read()
                if hashlib.sha256(data).hexdigest() != _YUNET_SHA256:
                    raise RuntimeError("YuNet checksum mismatch")
                path.parent.mkdir(exist_ok=True)
                path.write_bytes(data)
            _FACES = cv2.FaceDetectorYN.create(str(path), "", (640, 360), 0.7)
        except Exception:
            _FACES = False  # face scoring is a nice-to-have; never fail the analysis over it
    return _FACES


def _frame_quality(frame_bgr: np.ndarray) -> tuple[bool, float, float]:
    """(is_blank, sharpness, face_area_share) used to choose which frames the agent sees large."""
    small = cv2.resize(frame_bgr, (640, 360), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    if float(gray.std()) < 12:  # black / flat fade frame
        return True, 0.0, 0.0
    sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    detector = _face_detector()
    faces = detector.detect(small)[1] if detector else None
    area = float(sum(f[2] * f[3] for f in faces)) if faces is not None else 0.0
    return False, sharp, area / (640 * 360)


def _pick_detail_frames(scenes: list[dict[str, Any]], limit: int, duration: float) -> list[int]:
    """Indices of up to `limit` non-blank scenes to attach large: favours faces/people close-ups,
    readable (cleaned) text and sharpness; skips frames close in time (< duration / (2*limit))
    or that look like one already chosen (the contact sheet already covers everything)."""
    usable = [i for i, s in enumerate(scenes) if not s["blank"]]
    if not usable or limit <= 0:
        return []
    max_sharp = max(scenes[i]["sharp"] for i in usable) or 1.0
    score = {
        i: min(1.0, scenes[i]["faces"] * 100) * 2.0  # 1% of the frame = a clear close-up
        + min(1.0, scenes[i].get("text_chars", 0) / 60) * 0.75
        + (scenes[i]["sharp"] / max_sharp) * 0.5
        for i in usable
    }
    gap = duration / (2 * limit) if duration > 0 else 0
    chosen: list[int] = []
    for i in sorted(usable, key=lambda j: -score[j]):
        if all(
            abs(scenes[i]["ts"] - scenes[j]["ts"]) >= gap
            and ("gray" not in scenes[i] or float(np.mean(cv2.absdiff(scenes[i]["gray"], scenes[j]["gray"]))) >= 10)
            for j in chosen
        ):
            chosen.append(i)
        if len(chosen) >= limit:
            break
    return sorted(chosen)


def _contact_sheets(scenes: list[dict[str, Any]], cols: int, per_sheet: int, thumb_w: int, quality: int) -> list[dict[str, Any]]:
    """Chronological grids of every non-blank scene, each thumbnail stamped with its time."""
    tiles = [s for s in scenes if not s["blank"]]
    if not tiles:
        return []
    size = math.ceil(len(tiles) / math.ceil(len(tiles) / per_sheet))  # balanced: 18 -> 9 + 9, not 16 + 2
    sheets = []
    for i in range(0, len(tiles), size):
        chunk = tiles[i : i + size]
        h0, w0 = chunk[0]["frame"].shape[:2]
        th = max(1, round(thumb_w * h0 / w0))
        rows = math.ceil(len(chunk) / cols)
        sheet = np.zeros((rows * th, min(cols, len(chunk)) * thumb_w, 3), np.uint8)
        for k, s in enumerate(chunk):
            thumb = cv2.resize(s["frame"], (thumb_w, th), interpolation=cv2.INTER_AREA)
            label = format_timestamp(s["ts"])
            (tw, tht), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(thumb, (0, 0), (tw + 6, tht + 8), (0, 0, 0), -1)
            cv2.putText(thumb, label, (3, tht + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            r, c = divmod(k, cols)
            sheet[r * th : (r + 1) * th, c * thumb_w : (c + 1) * thumb_w] = thumb
        sheets.append(
            {
                "jenis": "contact_sheet",
                "waktu": f"{format_timestamp(chunk[0]['ts'])}-{format_timestamp(chunk[-1]['ts'])}",
                "detik": round(chunk[0]["ts"], 1),
                "base64": frame_to_compressed_base64(sheet, max_width=0, quality=quality),
            }
        )
    return sheets


def _ocr_frame(frame_bgr: np.ndarray) -> str:
    """Read on-screen text with RapidOCR, grouped into reading-order lines joined by ' | '."""
    out = _MODEL_CACHE.get_ocr()(frame_bgr)
    if out.boxes is None or not out.txts:
        return ""
    min_conf = _env_float("OCR_MIN_CONFIDENCE", 0.7)
    boxes = []
    for bbox, text, conf in zip(out.boxes, out.txts, out.scores):
        text = clean_text(text)
        if not text or conf < min_conf:
            continue
        ys = [p[1] for p in bbox]
        xs = [p[0] for p in bbox]
        boxes.append(((min(ys) + max(ys)) / 2, max(ys) - min(ys), min(xs), text))

    # Group boxes whose vertical centers are within half a box height into one line.
    lines: list[list[tuple[float, float, float, str]]] = []
    for box in sorted(boxes):
        if lines and abs(box[0] - lines[-1][0][0]) < max(box[1], lines[-1][0][1]) / 2:
            lines[-1].append(box)
        else:
            lines.append([box])
    return " | ".join(" ".join(b[3] for b in sorted(line, key=lambda b: b[2])) for line in lines)


def _compute_text_density(frame_bgr: np.ndarray) -> float:
    """Estimate text/chart density (0..100) using horizontal Sobel stroke detection."""
    small = cv2.resize(frame_bgr, (320, 180), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    abs_grad_x = cv2.convertScaleAbs(grad_x)
    _, thresh = cv2.threshold(abs_grad_x, 40, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 3))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    text_area = 0.0
    for cnt in contours:
        _x, _y, w, h = cv2.boundingRect(cnt)
        if 5 <= h <= 45 and w >= h * 1.2:
            text_area += float(w * h)

    return min(100.0, (text_area / (320.0 * 180.0)) * 200.0)


def _select_priority_candidates(
    items: list[tuple[float, float, float, np.ndarray, np.ndarray, bool]],
    limit: int,
) -> list[tuple[float, float, float, np.ndarray, np.ndarray, bool]]:
    """Select up to `limit` items preserving opening & final frames, ranking the rest by priority."""
    if limit <= 0:
        return []
    ordered = sorted(items, key=lambda item: item[0])
    if len(ordered) <= limit:
        return ordered
    if limit == 1:
        return [ordered[0]]

    opening = ordered[0]
    final = ordered[-1]
    middle = ordered[1:-1]
    top_middle = sorted(
        middle,
        key=lambda item: item[1] + (item[2] * 1.5),
        reverse=True,
    )[: max(0, limit - 2)]
    return sorted([opening, *top_middle, final], key=lambda item: item[0])


def _scaled_limit(duration_sec: float, floor: int, cap: int, every_sec: float) -> int:
    """One item per `every_sec` of video, clamped to [floor, cap] (floor = short-video default)."""
    return max(floor, min(cap, math.ceil(duration_sec / every_sec))) if every_sec > 0 else floor


def _scan_frames(cap: Any, path: str, step: int, fps: float, keyframes_only: bool):
    """(seconds, BGR frame) pairs to scan: every `step`-th frame, or only the keyframes.

    Keyframes-only skips decoding all other frames (~25x faster on long videos). Encoders put a
    keyframe at every shot cut plus every few seconds, so cuts are still caught; what can be missed
    is a gradual change inside one shot (slide bullets appearing), which the frames sent for
    OCR/captions still show at their own timestamp.
    """
    if keyframes_only:
        import av

        with av.open(path) as container:
            stream = container.streams.video[0]
            stream.codec_context.skip_frame = "NONKEY"
            stream.thread_type = "AUTO"
            offset = float(stream.start_time * stream.time_base) if stream.start_time else 0.0
            for frame in container.decode(stream):
                if frame.pts is not None:
                    yield float(frame.pts * frame.time_base) - offset, frame.to_ndarray(format="bgr24")
        return
    frame_idx = 0
    while cap.grab():
        if frame_idx % step == 0:
            ok, frame_bgr = cap.retrieve()
            if not ok or frame_bgr is None:
                return
            yield frame_idx / fps, frame_bgr
        frame_idx += 1


def extract_visual_context(
    video_path: str,
    threshold: float | None = None,
    sample_interval_sec: float | None = None,
    periodic_interval_sec: float | None = None,
    min_scene_gap_sec: float | None = None,
    max_scenes: int | None = None,
    max_base64_frames: int | None = None,
    max_width: int | None = None,
    jpeg_quality: int | None = None,
    proxy_path: str | None = None,
    time_offset: float = 0.0,
) -> dict[str, Any]:
    """Detect keyframes via scene cuts + periodic sampling + final frame + text density, then caption & compress.

    With proxy_path (a low-res copy of the same video) the scan runs on the proxy and only the
    chosen scenes are read back from video_path at full resolution for OCR, captions and images."""
    diff_threshold = threshold if threshold is not None else _env_float("SCENE_DIFF_THRESHOLD", 22.0)
    interval_sec = (
        sample_interval_sec if sample_interval_sec is not None else _env_float("SAMPLE_INTERVAL_SEC", 0.5)
    )
    base_periodic = (
        periodic_interval_sec
        if periodic_interval_sec is not None
        else _env_float("PERIODIC_INTERVAL_SEC", 2.0)
    )
    min_gap_sec = min_scene_gap_sec if min_scene_gap_sec is not None else _env_float("MIN_SCENE_GAP_SEC", 2.0)
    scene_limit = max_scenes if max_scenes is not None else _env_int("MAX_SCENES", 16)
    b64_limit = max_base64_frames if max_base64_frames is not None else _env_int("MAX_BASE64_FRAMES", 6)
    img_width = max_width if max_width is not None else _env_int("BASE64_MAX_WIDTH", 768)
    img_quality = jpeg_quality if jpeg_quality is not None else _env_int("BASE64_JPEG_QUALITY", 75)

    timings: dict[str, Any] = {}
    scan_mode = _env_str("SCAN_MODE", "auto").lower()  # auto | keyframe | full (full still uses the proxy if given)
    t_scan = time.perf_counter()
    cap = cv2.VideoCapture(proxy_path or video_path)
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open the video: {proxy_path or video_path}")

    # (timestamp_sec, diff_score, text_score, frame_bgr, small_gray, is_opening)
    candidates: list[tuple[float, float, float, np.ndarray, np.ndarray, bool]] = []
    duration_sec = 0

    try:
        raw_fps = cap.get(cv2.CAP_PROP_FPS)
        fps = raw_fps if raw_fps and not math.isnan(raw_fps) and raw_fps > 0 else 25.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        step = max(1, int(round(fps * max(0.1, interval_sec))))

        duration_estimate = (frame_count / fps) if frame_count > 0 else 0.0
        # Long videos get more scenes/images so coverage doesn't thin out (14 min: 56 scenes, 14 images).
        if max_scenes is None:
            scene_limit = _scaled_limit(
                duration_estimate, scene_limit, _env_int("MAX_SCENES_CAP", 60), _env_float("SCENE_EVERY_SEC", 15.0)
            )
        if max_base64_frames is None:
            b64_limit = _scaled_limit(
                duration_estimate, b64_limit, _env_int("MAX_BASE64_FRAMES_CAP", 10), _env_float("IMAGE_EVERY_SEC", 60.0)
            )
        effective_periodic = base_periodic
        if periodic_interval_sec is None and base_periodic > 0 and duration_estimate > 60.0:
            effective_periodic = max(base_periodic, duration_estimate / max(1, scene_limit))

        prev_gray: np.ndarray | None = None
        last_selected_sec = -min_gap_sec
        last_timestamp_sec = 0.0
        last_frame_bgr: np.ndarray | None = None
        last_gray: np.ndarray | None = None

        # auto: low-res proxy when there is one (same scenes as a full scan), else keyframes only for long
        # videos (6-24x faster but finds 52-83% of the on-screen text lines a full scan finds), else full.
        keyframes_only = scan_mode == "keyframe" or (
            scan_mode == "auto" and not proxy_path and duration_estimate >= _env_float("SCAN_KEYFRAME_MIN_SEC", 300)
        )
        timings["scan_mode"] = "keyframe" if keyframes_only else ("proxy" if proxy_path else "full")
        for timestamp_sec, frame_bgr in _scan_frames(cap, video_path if keyframes_only else (proxy_path or video_path), step, fps, keyframes_only):
            last_timestamp_sec = timestamp_sec

            small = cv2.resize(frame_bgr, (320, 180), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (5, 5), 0)

            last_frame_bgr = frame_bgr
            last_gray = gray

            if prev_gray is None:
                text_score = _compute_text_density(frame_bgr)
                candidates.append((timestamp_sec, float(diff_threshold), text_score, frame_bgr.copy(), gray.copy(), True))
                last_selected_sec = timestamp_sec
            else:
                diff_score = float(np.mean(cv2.absdiff(prev_gray, gray)))
                is_scene_cut = diff_score >= diff_threshold and (timestamp_sec - last_selected_sec) >= min_gap_sec
                is_periodic = effective_periodic > 0 and (timestamp_sec - last_selected_sec) >= effective_periodic
                if is_scene_cut or is_periodic:
                    text_score = _compute_text_density(frame_bgr)
                    candidates.append((timestamp_sec, diff_score, text_score, frame_bgr.copy(), gray.copy(), False))
                    last_selected_sec = timestamp_sec

            prev_gray = gray


        if frame_count > 0:
            duration_sec = int(round(frame_count / fps))
        else:
            duration_sec = int(round(last_timestamp_sec))

        # Always ensure a near-final frame is captured (e.g. final chart numbers / outro).
        if last_frame_bgr is not None and last_gray is not None and (last_timestamp_sec - last_selected_sec) >= 0.75:
            prev_cand_gray = candidates[-1][4] if candidates else last_gray
            final_diff = float(np.mean(cv2.absdiff(prev_cand_gray, last_gray)))
            final_text = _compute_text_density(last_frame_bgr)
            candidates.append(
                (
                    last_timestamp_sec,
                    max(final_diff, float(diff_threshold) * 0.6),
                    final_text,
                    last_frame_bgr.copy(),
                    last_gray.copy(),
                    False,
                )
            )
    finally:
        cap.release()

    if not candidates:
        return {
            "durasi_detik": duration_sec,
            "kronologi_visual": [],
            "lampiran_gambar": [],
        }

    # Deduplicate near-identical consecutive candidates, keeping the later frame (completed animation).
    deduped: list[tuple[float, float, float, np.ndarray, np.ndarray, bool]] = []
    for cand in candidates:
        if deduped:
            prev_cand = deduped[-1]
            consec_diff = float(np.mean(cv2.absdiff(prev_cand[4], cand[4])))
            if consec_diff < 1.5 and not prev_cand[5]:
                deduped[-1] = cand
                continue
        deduped.append(cand)

    kept_scenes = _select_priority_candidates(deduped, scene_limit) if scene_limit > 0 else deduped
    if proxy_path and timings.get("scan_mode") == "proxy":
        full = cv2.VideoCapture(video_path)
        try:
            sharp_scenes = []
            for ts, diff, text_score, frame_bgr, gray, opening in kept_scenes:
                full.set(cv2.CAP_PROP_POS_MSEC, ts * 1000.0)
                ok, hi = full.read()
                sharp_scenes.append((ts, diff, text_score, hi if ok and hi is not None else frame_bgr, gray, opening))
            kept_scenes = sharp_scenes
        finally:
            full.release()
        timings["scan_pakai_proxy"] = True
    _tick(timings, "scan_frame", t_scan)
    timings["kandidat_frame"] = len(candidates)

    scenes = []
    for ts, _diff, text_score, frame_bgr, gray, _opening in kept_scenes:
        blank, sharp, faces = _frame_quality(frame_bgr)
        scenes.append({"ts": ts + time_offset, "frame": frame_bgr, "gray": gray, "text_score": text_score, "blank": blank, "sharp": sharp, "faces": faces})

    # OCR every scene first so text recurring on most of them (logo, ad boards, footer) is dropped once.
    t0 = time.perf_counter()
    ocr_texts, recurring_text = _strip_recurring_text([_ocr_frame(s["frame"]) for s in scenes])
    _tick(timings, "ocr", t0)
    timings["jumlah_ocr"] = len(scenes)
    for s, text in zip(scenes, ocr_texts):
        s["text_chars"] = len(text)

    # Caption every non-blank scene, text or not: on-screen text alone says nothing about what happens.
    t0 = time.perf_counter()
    # Skipping frames that look like an already-captioned one was tried (eval/caption_dup_eval.py): the scan
    # already drops near-duplicates, so it skipped 0/85 frames on two talks and lost 2/8 descriptions on a podcast.
    to_caption = [i for i, s in enumerate(scenes) if not s["blank"]]
    captions = dict(zip(to_caption, _caption_frames([scenes[i]["frame"] for i in to_caption])))
    _tick(timings, "caption", t0)
    timings["jumlah_caption"] = len(to_caption)

    detail = set(_pick_detail_frames(scenes, b64_limit, duration_sec))
    visual_timeline: list[dict[str, Any]] = []
    prev_text = ""
    seen_captions: list[str] = []
    for i, s in enumerate(scenes):
        scene: dict[str, Any] = {"waktu": format_timestamp(s["ts"]), "detik": round(s["ts"], 1), "gambar_terlampir": i in detail}
        text = ocr_texts[i]
        if text:
            scene["teks_layar"] = _SAME_TEXT if visual_timeline and text == prev_text else text  # static slides
        caption = captions.get(i, "") or ("Layar kosong/gelap." if s["blank"] else "")
        if caption and not any(_similar(caption, c, 0.6) for c in seen_captions):  # shot seen before (talk show cuts back and forth)
            scene["deskripsi_visual"] = caption
            seen_captions.append(caption)
        scene["skor_teks"] = round(s["text_score"], 1)
        visual_timeline.append(scene)
        prev_text = text

    t0 = time.perf_counter()
    attached_images: list[dict[str, Any]] = []
    if _env_int("CONTACT_SHEET", 1):
        attached_images += _contact_sheets(
            scenes,
            cols=_env_int("SHEET_COLS", 4),
            per_sheet=_env_int("SHEET_FRAMES", 16),
            thumb_w=_env_int("SHEET_THUMB_WIDTH", 256),
            quality=img_quality,
        )
    for i in sorted(detail):
        attached_images.append(
            {
                "jenis": "frame",
                "waktu": format_timestamp(scenes[i]["ts"]),
                "detik": round(scenes[i]["ts"], 1),
                "base64": frame_to_compressed_base64(scenes[i]["frame"], max_width=img_width, quality=img_quality),
            }
        )
    # One small frame per scene for make_video_report; archived, never sent to the agent.
    thumb_w = _env_int("SCENE_THUMB_WIDTH", 480)
    scene_images = [
        {"detik": round(s["ts"], 1), "base64": frame_to_compressed_base64(s["frame"], max_width=thumb_w, quality=70)}
        for s in scenes
    ] if thumb_w > 0 else []
    _tick(timings, "kompres_gambar", t0)
    return {
        "durasi_detik": duration_sec,
        "kronologi_visual": visual_timeline,
        "lampiran_gambar": attached_images,
        "gambar_adegan": scene_images,
        "teks_berulang": recurring_text,
        "waktu": timings,
    }


def _filter_whisper_segments(
    segments: list[dict[str, Any]],
    no_speech_threshold: float,
    logprob_threshold: float,
    compression_ratio_threshold: float,
) -> tuple[list[dict[str, Any]], int]:
    """Drop likely hallucinated or non-speech Whisper segments; return (accepted, filtered_count)."""
    accepted: list[dict[str, Any]] = []
    filtered_count = 0
    for seg in segments:
        if (
            float(seg.get("no_speech_prob", 0.0) or 0.0) > no_speech_threshold
            or float(seg.get("avg_logprob", 0.0) or 0.0) < logprob_threshold
            or float(seg.get("compression_ratio", 0.0) or 0.0) > compression_ratio_threshold
        ):
            filtered_count += 1
            continue
        text = clean_text(seg.get("text"))
        if text:
            accepted.append({"start": float(seg.get("start", 0.0)), "end": float(seg.get("end", 0.0)), "text": text,
                             **({"words": seg["words"]} if seg.get("words") else {})})
    return accepted, filtered_count


def _segments_text(segments: list[dict[str, Any]]) -> str:
    return " ".join(f"[{format_timestamp(s['start'])}] {s['text']}" for s in segments)


def transcribe_audio_detailed(
    audio_path: str | None,
    model_name: str | None = None,
    language: str | None = None,
    task: str = "transcribe",
    context_text: str | Callable[[], str] = "",
) -> dict[str, Any]:
    """Transcribe an audio file using Whisper with anti-hallucination filtering and diagnostics.

    context_text (title, description, on-screen text) is used as a language hint when audio
    language detection is unsure. It may be a callable so the caller can compute it lazily
    (e.g. wait for OCR running in parallel) only when the hint is actually needed.
    """
    if not audio_path or not os.path.exists(audio_path):
        return {"text": "", "segments": [], "language": None, "accepted_segments": 0, "filtered_segments": 0, "status": "empty"}

    model = _MODEL_CACHE.get_whisper(model_name)
    chosen_lang = language.strip() if language and language.strip() else None
    chosen_task = "translate" if task == "translate" else "transcribe"
    use_vad = _env_int("WHISPER_VAD", 1) == 1  # skips music/noise: faster, fewer hallucinations

    timings: dict[str, Any] = {}
    t0 = time.perf_counter()
    try:
        audio = _decode_audio_cached(audio_path)  # works on video files too (PyAV)
    except Exception:  # no audio stream / undecodable
        audio = None
    _tick(timings, "decode_audio", t0)
    if audio is None or audio.size == 0:
        return {"text": "", "segments": [], "language": None, "accepted_segments": 0, "filtered_segments": 0, "status": "empty", "waktu": timings}

    # Word times let diarization split a segment where the speaker changes: batched segments run
    # ~27 s, and in a fast conversation most of them hold more than one voice.
    words = os.getenv("DIARIZE", "1").strip() != "0" and audio.size / 16000 >= _env_int("DIARIZE_MIN_SEC", 600)

    def run(lang: str | None) -> dict[str, Any]:
        t_run = time.perf_counter()
        # Batched decoding of VAD chunks: 5.5x faster on GPU at the same WER (26.5-min talk:
        # 161 s -> 29 s, WER 5.6% both). Needs VAD to cut chunks; 0 = old sequential path.
        batch = _env_int("WHISPER_BATCH_SIZE", 16 if get_device() == "cuda" else 0)
        if batch > 1 and use_vad:
            from faster_whisper import BatchedInferencePipeline

            segs, info = BatchedInferencePipeline(model).transcribe(
                audio, language=lang, task=chosen_task, batch_size=batch,
                beam_size=_env_int("WHISPER_BEAM_SIZE", 1),  # greedy: same speed, WER 4.2% vs 4.8% (turbo)
                word_timestamps=words,
            )
        else:
            segs, info = model.transcribe(
                audio,
                language=lang,
                task=chosen_task,
                vad_filter=use_vad,
                condition_on_previous_text=False,
                word_timestamps=words,
            )
        segments = [
            {
                "start": sg.start,
                "end": sg.end,
                "text": sg.text,
                "avg_logprob": sg.avg_logprob,
                "no_speech_prob": sg.no_speech_prob,
                "compression_ratio": sg.compression_ratio,
                **({"words": [(w.start, w.end, w.word) for w in sg.words]} if sg.words else {}),
            }
            for sg in segs
        ]
        _tick(timings, "transkripsi", t_run)
        return {"segments": segments, "language": info.language, "text": " ".join(x["text"] for x in segments)}

    low_confidence = audio_unsure = False
    if chosen_lang:
        result = run(chosen_lang)
        lang_method, lang_prob = "manual", None
    else:
        t0 = time.perf_counter()
        audio_probs = _detect_language(model, audio, use_vad)
        _tick(timings, "deteksi_bahasa", t0)
        top_lang, lang_prob = max(audio_probs.items(), key=lambda kv: kv[1])
        confident = lang_prob >= _env_float("WHISPER_LANG_CONFIDENCE", 0.8)
        audio_unsure = not confident
        t0 = time.perf_counter()
        text_cands = [] if confident else _text_language_candidates(
            context_text() if callable(context_text) else context_text
        )
        if not confident:
            _tick(timings, "tunggu_ocr_untuk_petunjuk_bahasa", t0)
        if confident:
            lang_method = "deteksi_audio"
        elif text_cands:
            # Noisy/short audio fools audio language ID (English call misread as Hindi, and
            # Whisper's own logprob even prefers the wrong language), so the video's text picks
            # the candidates; audio only breaks ties between close ones (e.g. id vs ms).
            hint = max(text_cands, key=lambda c: audio_probs.get(c, 0.0))
            lang_method = (
                f"petunjuk_teks {'/'.join(text_cands)} -> {hint} "
                f"(audio menebak {top_lang}={lang_prob:.2f})"
            )
            top_lang, lang_prob = hint, None
        else:
            lang_method = "deteksi_audio_ragu"
            low_confidence = True
        result = run(top_lang)

    no_speech_thr = _env_float("WHISPER_NO_SPEECH_THRESHOLD", 0.6)
    logprob_thr = _env_float("WHISPER_LOGPROB_THRESHOLD", -1.0)
    comp_ratio_thr = _env_float("WHISPER_COMPRESSION_RATIO_THRESHOLD", 2.4)

    segments = list(result.get("segments") or [])
    accepted, filtered_count = _filter_whisper_segments(
        segments,
        no_speech_threshold=no_speech_thr,
        logprob_threshold=logprob_thr,
        compression_ratio_threshold=comp_ratio_thr,
    )
    if audio_unsure and sum(len(seg["text"].split()) for seg in accepted) <= 2:
        # Unsure language + a word or two over the whole file = Whisper's "you" / "Thank you." on music.
        filtered_count += len(accepted)
        accepted = []

    if accepted:
        status = "ok"
    elif filtered_count > 0:
        status = "no_speech_or_music"
    else:
        fallback_text = clean_text(result.get("text"))
        accepted = [{"start": 0.0, "end": 0.0, "text": fallback_text}] if fallback_text else []
        status = "ok" if accepted else "empty"

    score = _transcript_score(result)
    repeated = _looks_like_repetition_hallucination(accepted)
    if not accepted:
        reliability = None
    elif low_confidence or repeated:
        reliability = "rendah"
    elif score > -0.5:
        reliability = "tinggi"
    elif score > -0.8:
        reliability = "sedang"
    else:
        reliability = "rendah"

    return {
        "text": _segments_text(accepted),
        "segments": accepted,
        "source": "whisper",
        "language": result.get("language"),
        "language_method": lang_method,
        "language_prob": round(lang_prob, 2) if lang_prob is not None else None,
        "reliability": reliability,
        "accepted_segments": len(accepted),
        "waktu": timings,
        "filtered_segments": filtered_count,
        "status": status,
    }


def _looks_like_repetition_hallucination(segments: list[dict[str, Any]]) -> bool:
    """Whisper loops repeat the same real sentence (3+ words) over and over. Short fillers
    ("Yeah.", "Okay.") repeat in any normal talk and must not count."""
    from collections import Counter

    counts = Counter(s["text"].lower() for s in segments if len(s["text"].split()) >= 3)
    looped = sum(n for n in counts.values() if n >= 2)
    return looped >= 2 and looped / max(1, len(segments)) >= 0.2


def _detect_language(model: Any, audio: np.ndarray, use_vad: bool) -> dict[str, float]:
    """Return Whisper's {language: probability}, judged on speech parts when VAD is on.

    Only the first LANG_DETECT_MAX_SEC (default 300 s) is examined: VAD over a whole long
    video cost ~12 s for no better answer.
    """
    clip = audio[: int(16000 * _env_float("LANG_DETECT_MAX_SEC", 300.0))]
    _, _, all_probs = model.detect_language(audio=clip, vad_filter=use_vad, language_detection_segments=3)
    return dict(all_probs)


_AUDIO_CACHE: dict[str, np.ndarray] = {}
_AUDIO_CACHE_LOCK = threading.Lock()


def _decode_audio_cached(path: str) -> np.ndarray:
    """Decode once per file: subtitle language check and transcription share the same audio."""
    from faster_whisper import decode_audio

    with _AUDIO_CACHE_LOCK:
        if path not in _AUDIO_CACHE:
            _AUDIO_CACHE.clear()  # ponytail: keep only the latest file (~4 MB per audio minute)
            # PyAV: 6.3 s for 51 min; the ffmpeg CLI piped s16le took 12.6 s (same samples).
            _AUDIO_CACHE[path] = decode_audio(path)
        return _AUDIO_CACHE[path]


def _text_language_candidates(text: str, margin: float = 0.15, min_total: float = 0.6) -> list[str]:
    """Whisper-supported languages the video's text (title, description, OCR) is likely in.

    Returns the top languages within `margin` of the best (close pairs like id/ms stay together
    for audio to decide), or [] when the text is too short or the guess is spread too thin.
    """
    if len(re.findall(r"[^\W\d_]{2,}", text)) < 5:  # too few real words to judge
        return []
    global _LANG_DETECTOR
    if _LANG_DETECTOR is None:
        from lingua import LanguageDetectorBuilder

        _LANG_DETECTOR = LanguageDetectorBuilder.from_all_languages().build()
    ranked = _LANG_DETECTOR.compute_language_confidence_values(text)
    close = [c for c in ranked[:3] if c.value >= ranked[0].value - margin]
    if sum(c.value for c in close) < min_total:
        return []
    codes = [c.language.iso_code_639_1.name.lower() for c in close]
    from faster_whisper.tokenizer import _LANGUAGE_CODES

    return [c for c in codes if c in _LANGUAGE_CODES]


_LANG_DETECTOR: Any = None


def _transcript_score(result: dict[str, Any]) -> float:
    """Duration-weighted mean avg_logprob of segments (higher = Whisper more confident)."""
    segs = result.get("segments") or []
    total = sum(max(0.01, s["end"] - s["start"]) for s in segs)
    if not segs or total <= 0:
        return float("-inf")
    return sum(s["avg_logprob"] * max(0.01, s["end"] - s["start"]) for s in segs) / total


def transcribe_audio(
    audio_path: str | None,
    model_name: str | None = None,
    language: str | None = None,
    task: str = "transcribe",
) -> str:
    """Transcribe an audio file using Whisper and return timestamped text."""
    return transcribe_audio_detailed(
        audio_path=audio_path,
        model_name=model_name,
        language=language,
        task=task,
    )["text"]


def analyze_video_file(
    video_path: str,
    audio_path: str | None = None,
    source_url: str = "local://file",
    whisper_model: str | None = None,
    language: str | None = None,
    task: str = "transcribe",
    threshold: float | None = None,
    sample_interval_sec: float | None = None,
    periodic_interval_sec: float | None = None,
    min_scene_gap_sec: float | None = None,
    max_scenes: int | None = None,
    max_base64_frames: int | None = None,
    max_width: int | None = None,
    jpeg_quality: int | None = None,
    duration_hint: float | None = None,
    source_metadata: dict[str, Any] | None = None,
    subtitles: dict[str, Any] | None = None,
    proxy_path: str | None = None,
    audio_cache_key: str | None = None,
    time_offset: float = 0.0,
) -> dict[str, Any]:
    """Visual scenes (OCR + captions) and speech, merged into one timeline.

    time_offset: video_path is a clip that starts this many seconds into the source; every time in
    the result is shifted to source time.

    Visual analysis runs in a worker thread while Whisper runs here (B2: total time ~= the slower
    of the two). Platform subtitles, when given, replace Whisper entirely.
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")

    meta = source_metadata or {}
    with ThreadPoolExecutor(max_workers=1) as pool:
        t_start = time.perf_counter()

        def visual_job(**kw: Any) -> dict[str, Any]:
            t0 = time.perf_counter()
            res = extract_visual_context(**kw)
            _tick(res["waktu"], "total", t0)
            return res

        visual_future = pool.submit(
            visual_job,
            video_path=video_path,
            threshold=threshold,
            sample_interval_sec=sample_interval_sec,
            periodic_interval_sec=periodic_interval_sec,
            min_scene_gap_sec=min_scene_gap_sec,
            max_scenes=max_scenes,
            max_base64_frames=max_base64_frames,
            max_width=max_width,
            jpeg_quality=jpeg_quality,
            proxy_path=proxy_path,
            time_offset=time_offset,
        )

        def context_text() -> str:
            # Only called when audio language ID is unsure; then it waits for OCR to finish.
            parts = [meta.get("judul", ""), meta.get("deskripsi_sumber", "")] + [
                s.get("teks_layar", "").replace(" | ", ". ")
                for s in visual_future.result()["kronologi_visual"]
                if s.get("teks_layar") != _SAME_TEXT  # Indonesian placeholder would skew the hint
            ]
            return re.sub(r"https?://\S+", " ", " ".join(parts))

        t_audio = time.perf_counter()
        cached_audio = load_result(audio_cache_key) if audio_cache_key and not subtitles else None
        if subtitles:
            audio_result = _subtitle_audio_result(subtitles)
            audio_result["waktu"] = {}
        elif cached_audio:  # same video + Whisper settings, other visual params: skip Whisper
            audio_result = cached_audio
            audio_result["waktu"] = {"dari_arsip": True}
        else:
            audio_result = transcribe_audio_detailed(
                audio_path if audio_path and os.path.exists(audio_path) else video_path,
                model_name=whisper_model,
                language=language,
                task=task,
                context_text=context_text,
            )
            if audio_cache_key and audio_result.get("status") != "empty":
                save_result(audio_cache_key, audio_result)
        audio_timings = audio_result.get("waktu") or {}
        _tick(audio_timings, "total", t_audio)
        visual_result = visual_future.result()
        wall = time.perf_counter() - t_start

    visual_timings = visual_result.get("waktu") or {}
    processing_times = {
        "total_analisis": round(wall, 2),
        "visual": visual_timings,
        "audio": audio_timings,
        "hemat_karena_paralel": round(max(0.0, visual_timings.get("total", 0) + audio_timings.get("total", 0) - wall), 2),
    }

    duration_seconds = visual_result["durasi_detik"]
    if duration_seconds <= 0 and duration_hint:
        duration_seconds = int(round(float(duration_hint)))

    scenes = visual_result["kronologi_visual"]
    metadata: dict[str, Any] = {"url": source_url, "durasi_detik": duration_seconds, "jumlah_adegan": len(scenes)}
    metadata.update(meta)
    if visual_result.get("teks_berulang"):
        metadata["teks_tetap_di_layar"] = visual_result["teks_berulang"]  # logo/watermark, removed per scene

    segments = audio_result.get("segments") or []
    condensed = None
    mode = os.getenv("CONDENSE", "auto").strip().lower()
    speakers = None
    do_condense = mode == "1" or (mode == "auto" and len(_segments_text(segments)) / 4 > _env_int("CONDENSE_MIN_TOKENS", 6000))
    if do_condense:
        import condense

        if os.getenv("DIARIZE", "1").strip() != "0" and segments:
            t0 = time.perf_counter()
            try:
                turns = condense.diarize(_decode_audio_cached(audio_path if audio_path and os.path.exists(audio_path) else video_path), segments)
                segments = condense.split_by_speaker(segments, turns)
                talk: dict[str, float] = {}
                for seg in segments:
                    talk[seg["pembicara"]] = talk.get(seg["pembicara"], 0.0) + seg["end"] - seg["start"]
                total = sum(talk.values()) or 1.0
                speakers = {k: f"{round(100 * v / total)}% waktu bicara" for k, v in sorted(talk.items())}
            except Exception as exc:  # diarization is a bonus, never fail the analysis
                speakers = {"error": f"{type(exc).__name__}: {str(exc)[:120]}"}
            _tick(processing_times, "diarisasi", t0)
    if time_offset:  # diarization above read the clip's own audio, so shift only now
        segments = [{**{k: v for k, v in s.items() if k != "words"}, "start": s["start"] + time_offset, "end": s["end"] + time_offset} for s in segments]
    if do_condense:
        t0 = time.perf_counter()
        condensed = condense.condense(segments, duration_seconds + time_offset, meta.get("bab"), origin=time_offset)
        _tick(processing_times, "ringkas_transkrip", t0)

    sources = {"subtitle_manual": "subtitle platform (manual)", "subtitle_auto": "subtitle otomatis platform"}
    result = {
        "metadata": metadata,
        "audio_info": {
            "sumber_transkrip": sources.get(audio_result.get("source", ""), "whisper"),
            "bahasa_terdeteksi": audio_result["language"],
            "keyakinan_bahasa": audio_result.get("language_prob"),
            "metode_bahasa": audio_result.get("language_method"),
            "keandalan_transkrip": audio_result.get("reliability"),
            "segmen_diterima": audio_result["accepted_segments"],
            "segmen_dibuang_halusinasi": audio_result["filtered_segments"],
            "status": audio_result["status"],
            **({"pembicara": speakers} if condensed and speakers else {}),
        },
        "catatan_untuk_agent": _agent_notes(audio_result, scenes, bool(condensed)),
        "bab": (condensed or {}).get("bab"),
        "timeline": _build_timeline(scenes, [] if condensed else segments),
        "lampiran_gambar": visual_result["lampiran_gambar"],
        "gambar_adegan": visual_result.get("gambar_adegan") or None,
        "kutipan_kunci": (condensed or {}).get("kutipan_kunci"),
        "waktu_proses_detik": processing_times,
        "transkrip_lengkap": [{"start": round(x["start"], 2), "end": round(x["end"], 2), "text": x["text"], **({"pembicara": x["pembicara"]} if x.get("pembicara") else {})} for x in segments],
    }
    return {k: v for k, v in result.items() if v is not None}


# What the agent gets, in this order: the chapter map early and the key quotes last (LLMs use the
# start and end of a long context best; Liu et al. 2023). transkrip_lengkap stays server-side.
AGENT_KEYS = ("metadata", "audio_info", "catatan_untuk_agent", "bab", "timeline", "kutipan_kunci", "waktu_proses_detik")


def agent_view(result: dict[str, Any]) -> dict[str, Any]:
    return {k: result[k] for k in AGENT_KEYS if k in result}


def _image_tokens(uri: str) -> int:
    """Claude's image cost: width * height / 750 after scaling the long side to <= 1568 px."""
    import base64
    import io

    w, h = Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[-1]))).size
    s = min(1.0, 1568 / max(w, h))
    return math.ceil(w * s * h * s / 750)


def fit_to_budget(view: dict[str, Any], images: list[dict[str, Any]], budget: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Trim the reply (text + images) to about `budget` tokens, cheapest losses first: detail frames,
    then contact sheets, then long speech, then every other scene, then chapter excerpts and quotes.
    The archive keeps everything; the trimmed parts stay reachable through the other tools."""
    import copy

    view, kept = copy.deepcopy(view), [(img, _image_tokens(img.get("base64", ""))) for img in images]
    dropped: list[str] = []

    def total() -> int:  # ~3 chars per token: JSON punctuation and Indonesian run denser than English prose
        return len(json.dumps(view, ensure_ascii=False)) // 3 + sum(t for _, t in kept)

    for kind, label in (("frame", "frame detail"), ("contact_sheet", "contact sheet")):
        while total() > budget and any(i.get("jenis", "frame") == kind for i, _ in kept):
            idx = max(k for k, (i, _) in enumerate(kept) if i.get("jenis", "frame") == kind)
            img = kept.pop(idx)[0]
            dropped.append(f"{label} {img.get('waktu', '')}")
            for scene in view.get("timeline", []):
                if kind == "frame" and scene.get("detik") == img.get("detik"):
                    scene["gambar_terlampir"] = False
    timeline = view.get("timeline") or []
    if total() > budget and any(len(s.get("ucapan", "")) > 300 for s in timeline):
        for s in timeline:
            if len(s.get("ucapan", "")) > 300:
                s["ucapan"] = s["ucapan"][:300] + " ..."
        dropped.append("ucapan dipotong 300 huruf per adegan")
    while total() > budget and len(view.get("timeline") or []) > 4:
        view["timeline"] = view["timeline"][::2]
        dropped.append(f"timeline dijarangkan ke {len(view['timeline'])} adegan")
    if total() > budget and view.get("kutipan_kunci"):
        view.pop("kutipan_kunci")
        dropped.append("kutipan_kunci")
    if total() > budget and view.get("bab"):
        for c in view["bab"]:
            c["inti"] = c.get("inti", [])[:2]
        dropped.append("inti bab dipotong ke 2 kalimat")
    view["anggaran_token"] = {"batas": budget, "perkiraan": total(), "dipangkas": dropped}
    if dropped:
        view.setdefault("catatan_untuk_agent", []).append(
            "Jawaban dipangkas agar muat token_budget (lihat anggaran_token.dipangkas). Detail tetap bisa diambil: "
            "extract_video_frames untuk gambar, get_transcript_range / search_transcript untuk ucapan, "
            "atau analyze_video_url dengan start_sec/end_sec untuk satu bagian."
        )
    return view, [img for img, _ in kept]


def _subtitle_audio_result(subs: dict[str, Any]) -> dict[str, Any]:
    """Shape platform subtitles like a Whisper result."""
    segments = [
        {"start": float(s["start"]), "end": float(s["end"]), "text": clean_text(s["text"])}
        for s in subs["segments"] if clean_text(s["text"])
    ]
    manual = subs["kind"] == "manual"
    return {
        "text": _segments_text(segments),
        "segments": segments,
        "source": "subtitle_manual" if manual else "subtitle_auto",
        "language": subs["lang"],
        "language_method": "subtitle_platform",
        "language_prob": None,
        "reliability": "tinggi" if manual else "sedang",
        "accepted_segments": len(segments),
        "filtered_segments": 0,
        "status": "ok" if segments else "empty",
    }


def _build_timeline(scenes: list[dict[str, Any]], segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Attach each speech segment to the scene on screen when it starts (A1: one merged timeline)."""
    timeline = [{k: v for k, v in s.items() if k != "skor_teks"} for s in scenes]
    if not timeline:
        return [{"waktu": "00:00", "detik": 0.0, "ucapan": _segments_text(segments)}] if segments else []
    starts = [t["detik"] for t in timeline]
    spoken: dict[int, list[dict[str, Any]]] = {}
    for seg in segments:
        spoken.setdefault(max(0, bisect.bisect_right(starts, seg["start"]) - 1), []).append(seg)
    for i, segs in spoken.items():
        timeline[i]["ucapan"] = _segments_text(segs)
    return timeline


def _agent_notes(audio_result: dict[str, Any], scenes: list[dict[str, Any]], condensed: bool = False) -> list[str]:
    """Short reliability hints so the consuming agent knows what to trust."""
    notes = [
        "Video panjang, ucapan diringkas: 'bab' berisi kalimat asli bertimestamp yang dipilih per bab, 'kutipan_kunci' (di akhir) "
        "berisi kalimat spesifik. Ini cuplikan, bukan transkrip lengkap: untuk kalimat utuh panggil get_transcript_range "
        "(url, detik mulai-selesai) atau search_transcript (url, pertanyaan) sebelum menyimpulkan sesuatu tidak dibahas.",
        "S1, S2, ... = pembicara hasil diarisasi otomatis (S1 paling banyak bicara); namanya tidak diketahui, tebak dari judul/konteks dan bisa keliru.",
    ] if condensed else []
    notes += [
        "timeline: tiap adegan berisi teks_layar (OCR)" + ("." if condensed else " dan ucapan yang terdengar sejak adegan itu muncul sampai adegan berikutnya."),
        "Gambar terlampir dan teks_layar (OCR) adalah sumber paling andal; teks_layar bisa salah eja, cek gambarnya.",
        "Gambar: contact sheet berisi semua adegan berurutan (waktu tertulis di tiap kotak) + beberapa frame besar pilihan (gambar_terlampir=true).",
        "Untuk detail di antara adegan (angka grafik yang beranimasi, kode, slide), panggil extract_video_frames dengan nilai 'detik'.",
    ]
    if any("deskripsi_visual" in s for s in scenes):
        notes.append("deskripsi_visual adalah caption otomatis (Florence-2) dan bisa keliru; cocokkan dengan gambar sebelum dijadikan fakta.")
    if audio_result.get("reliability") == "rendah":
        notes.append("Transkrip berkeandalan rendah; ulangi dengan parameter language bila bahasa video diketahui.")
    elif audio_result["status"] != "ok":
        notes.append("Tidak ada ucapan yang terdeteksi (hanya musik/bising atau hening).")
    return notes


def _spoken_language(media_path: str, model_name: str | None = None) -> str | None:
    """Whisper's language guess for the speech in media_path, or None if unsure / no audio."""
    try:
        audio = _decode_audio_cached(media_path)
    except Exception:
        return None
    if audio.size == 0:
        return None
    probs = _detect_language(_MODEL_CACHE.get_whisper(model_name), audio, _env_int("WHISPER_VAD", 1) == 1)
    lang, prob = max(probs.items(), key=lambda kv: kv[1])
    return lang if prob >= _env_float("WHISPER_LANG_CONFIDENCE", 0.8) else None


def _probe_duration(path: str) -> float:
    cap = cv2.VideoCapture(path)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 0
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        return float(frames / fps) if fps > 0 and not math.isnan(fps) and frames > 0 else 0.0
    finally:
        cap.release()


def _load_sidecar(path: Path | None, key: str) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8")) if path and path.exists() else None
    except (OSError, ValueError):
        return None
    return data["result"] if data and data.get("key") == key else None


def analyze_video_url(
    url: str,
    whisper_model: str | None = None,
    language: str | None = None,
    task: str = "transcribe",
    threshold: float | None = None,
    sample_interval_sec: float | None = None,
    periodic_interval_sec: float | None = None,
    min_scene_gap_sec: float | None = None,
    max_scenes: int | None = None,
    max_base64_frames: int | None = None,
    max_width: int | None = None,
    jpeg_quality: int | None = None,
    start_sec: float | None = None,
    end_sec: float | None = None,
    refresh: bool = False,
) -> dict[str, Any]:
    """Analyze a video URL or local video file, whole or only [start_sec, end_sec). Results are
    archived on disk permanently (small: JSON + keyframes), so repeat calls, new sessions, server
    restarts, and even dead links get the result back instantly without the (large, short-lived)
    video file. refresh=True forces a re-analysis.
    """
    source = normalize_source(url)
    local = is_local(source)
    # Range params join the key only when set, so archives made before they existed still match.
    params = {
        k: v for k, v in locals().items()
        if k not in ("url", "source", "local", "refresh") and not (k in ("start_sec", "end_sec") and v is None)
    }
    stamp = ""
    if local:  # a file edited in place must not answer from its old archive
        st = os.stat(source)
        stamp = f"|{st.st_size}|{int(st.st_mtime)}"
    key = source + stamp + "|" + repr(sorted(params.items()))
    sidecar = Path(source + ".videocontext.json") if local and os.getenv("LOCAL_SIDECAR", "0") == "1" else None
    t_total = time.perf_counter()
    if not refresh:
        archived = load_result(key) or _load_sidecar(sidecar, key)
        if archived is not None:
            original = archived.get("waktu_proses_detik")
            archived["waktu_proses_detik"] = {
                "sumber": "arsip (tanpa analisis ulang)",
                "total": round(time.perf_counter() - t_total, 3),
                "analisis_asli": original,
            }
            _log_timing(source, archived["waktu_proses_detik"])
            return archived

    pre_timings: dict[str, Any] = {}
    t0 = time.perf_counter()
    video_path, info = get_media(source, _env_int("MAX_VIDEO_HEIGHT", 720))
    _tick(pre_timings, "unduh_video", t0)
    pre_timings["video_dari_cache"] = bool(info.get("_dari_cache"))
    duration = float(info.get("duration") or 0) or _probe_duration(video_path)

    ranged = start_sec is not None or end_sec is not None
    lo, hi = 0.0, duration
    if ranged:
        lo = max(0.0, float(start_sec or 0))
        hi = float(end_sec) if end_sec is not None else duration
        if duration > 0:
            hi = min(hi, duration)
        if hi - lo < 1:
            raise ValueError(f"Empty range: start_sec={start_sec}, end_sec={end_sec}, video length {duration:.0f} s.")
        t0 = time.perf_counter()
        video_path, lo = cut_clip(video_path, lo, hi)  # lo moves back to a keyframe (no re-encode)
        _tick(pre_timings, "potong_rentang", t0)

    t0 = time.perf_counter()
    if local:
        subtitles = local_subtitles(source) if os.getenv("USE_PLATFORM_SUBTITLES", "1").strip() != "0" else None
        if subtitles:
            subtitles["lang"] = language
    else:
        subtitles = fetch_subtitles(info, language=language, task=task)
        use_subs = os.getenv("USE_PLATFORM_SUBTITLES", "1").strip() != "0"
        if use_subs and subtitles is None and not language and not info.get("language") and (
            info.get("subtitles") or info.get("automatic_captions")
        ):
            # Platform didn't say which language is spoken: ask Whisper (one ~1 s LID pass), retry.
            spoken = _spoken_language(video_path, whisper_model)
            if spoken:
                subtitles = fetch_subtitles(info, language=spoken, task=task)
    if ranged and subtitles:  # clip time: analyze_video_file shifts everything back by lo
        subtitles = {**subtitles, "segments": [
            {**s, "start": s["start"] - lo, "end": min(s["end"], hi) - lo} for s in subtitles["segments"] if lo <= s["start"] < hi
        ]}
    _tick(pre_timings, "cari_subtitle", t0)
    proxy = None
    proxy_h = _env_int("SCAN_PROXY_HEIGHT", 240)
    if not local and not ranged and proxy_h > 0 and duration >= _env_float("SCAN_PROXY_MIN_SEC", 300):
        t0 = time.perf_counter()
        proxy = get_scan_proxy(source, proxy_h)
        _tick(pre_timings, "unduh_proxy_scan", t0)
    range_tag = f"|{lo:.1f}-{hi:.1f}" if ranged else ""
    result = analyze_video_file(
        video_path=video_path,
        source_url=source,
        whisper_model=whisper_model,
        language=language,
        task=task,
        threshold=threshold,
        sample_interval_sec=sample_interval_sec,
        periodic_interval_sec=periodic_interval_sec,
        min_scene_gap_sec=min_scene_gap_sec,
        max_scenes=max_scenes,
        max_base64_frames=max_base64_frames,
        max_width=max_width,
        jpeg_quality=jpeg_quality,
        duration_hint=(hi - lo) if ranged else (duration or None),
        source_metadata=source_metadata(info),
        subtitles=subtitles,
        proxy_path=proxy,
        # The archive key holds every param, so changing only max_scenes used to re-run Whisper.
        audio_cache_key="audio|" + source + stamp + range_tag + "|" + repr((whisper_model or _env_str("WHISPER_MODEL", "base"), language, task)),
        time_offset=lo,
    )
    meta = result["metadata"]
    meta["dianalisis_pada"] = time.strftime("%Y-%m-%d %H:%M")
    if ranged:
        meta["durasi_detik"] = int(round(duration)) or meta.get("durasi_detik")
        meta["rentang"] = {"mulai": round(lo, 1), "selesai": round(hi, 1), "waktu": f"{format_timestamp(lo)}-{format_timestamp(hi)}"}
        result["catatan_untuk_agent"].insert(0, (
            f"Hanya rentang {meta['rentang']['waktu']} yang dianalisis (semua waktu tetap waktu asli video). "
            "Untuk bagian lain panggil lagi dengan start_sec/end_sec lain, atau tanpa keduanya untuk seluruh video."
        ))
    result["waktu_proses_detik"] = {
        "sumber": "analisis baru",
        "total": round(time.perf_counter() - t_total, 2),
        **pre_timings,
        **result.get("waktu_proses_detik", {}),
    }
    save_result(key, result)
    if sidecar:
        try:
            sidecar.write_text(json.dumps({"key": key, "result": result}, ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass  # read-only folder: the archive above still has it
    segments = result.get("transkrip_lengkap", [])
    if ranged:  # merge into what other ranges / a full run already stored
        old = (load_result("transcript|" + source) or {}).get("segmen") or []
        segments = sorted([s for s in old if not lo <= s["start"] < hi] + segments, key=lambda s: s["start"])
    save_result("transcript|" + source, {"segmen": segments})
    _log_timing(source, result["waktu_proses_detik"])
    return result


_TRANSCRIPT_INDEX: dict[str, tuple[list[dict[str, Any]], Any]] = {}


def transcript_tool(url: str, start: float | None = None, end: float | None = None, query: str | None = None, top_k: int = 6) -> dict[str, Any]:
    """Full transcript access for an analyzed video: a time range, or a semantic search."""
    import condense

    valid_url = normalize_source(url)
    stored = load_result("transcript|" + valid_url)
    if not stored or not stored.get("segmen"):
        return {"error": "Transkrip belum ada: panggil analyze_video_url untuk video ini dulu."}
    segments = stored["segmen"]
    if query:
        if valid_url not in _TRANSCRIPT_INDEX:  # ponytail: unbounded per-process cache, fine for a few videos
            sents = condense.sentences(segments)
            _TRANSCRIPT_INDEX[valid_url] = (sents, condense.embed([x["text"] for x in sents]))
        sents, emb = _TRANSCRIPT_INDEX[valid_url]
        return {"query": query, "hasil": condense.search(sents, emb, query, top_k)}
    lo, hi = float(start or 0), float(end if end is not None else (start or 0) + 300)
    return {"waktu": f"{format_timestamp(lo)}-{format_timestamp(hi)}", "teks": condense.transcript_range(segments, lo, hi)}


def report_dir() -> Path:
    root = Path(os.getenv("REPORT_DIR") or Path(__file__).with_name(".cache") / "reports")
    root.mkdir(parents=True, exist_ok=True)
    return root


def report_tool(url: str, chapters: list[dict[str, Any]] | None = None, refresh: bool = False) -> dict[str, Any]:
    """Write the HTML recap for a video (analyzing it first if needed) and return where it is."""
    import condense
    import report

    result = analyze_video_url(url, refresh=refresh)
    if not result.get("gambar_adegan"):  # archived before scene images were kept
        result = analyze_video_url(url, refresh=True)
    meta = result.get("metadata", {})
    # Same chapter cuts as the analysis, but a recap-sized excerpt budget (2-3 sentences a chapter).
    bab = (condense.condense(
        result.get("transkrip_lengkap") or [], float(meta.get("durasi_detik") or 0), meta.get("bab"),
        budget_tokens=_env_int("REPORT_SUMMARY_TOKENS", 1500),
    ) or {}).get("bab") or [{"mulai": 0.0}]
    for c, extra in zip(bab, chapters or []):  # agent-written titles/summaries, matched by chapter order
        c.update({k: v for k, v in extra.items() if k in ("judul", "ringkasan") and v})
    name = hashlib.sha1(normalize_source(url).encode("utf-8")).hexdigest()[:16] + ".html"
    path = report_dir() / name
    path.write_text(report.build(result, bab), encoding="utf-8")
    return {
        "file": str(path),
        "http_path": "/reports/" + name,
        "bab": [{"no": i + 1, "mulai": c.get("mulai", 0.0), "judul": c.get("judul", "")} for i, c in enumerate(bab)],
    }


def _log_timing(url: str, timings: dict[str, Any]) -> None:
    """One JSON line per call on stderr (safe for MCP stdio; shows in the client's MCP log)."""
    import json
    import sys

    print(f"[video-to-context] {url} waktu_proses_detik={json.dumps(timings, ensure_ascii=False)}", file=sys.stderr, flush=True)


def extract_frames_at_timestamps(
    url: str,
    timestamps: list[float] | None = None,
    max_width: int = 960,
    jpeg_quality: int = 80,
    start_sec: float | None = None,
    end_sec: float | None = None,
    count: int = 6,
) -> dict[str, Any]:
    """Sharp frames at given timestamps (seconds), or `count` evenly spaced frames across
    [start_sec, end_sec] (a burst, for motion or fast scrolling), from a URL or local file."""
    valid_url = normalize_source(url)
    if not timestamps and start_sec is not None and end_sec is not None and end_sec > start_sec:
        n = max(2, min(10, int(count)))
        timestamps = [start_sec + (end_sec - start_sec) * i / (n - 1) for i in range(n)]
    if not timestamps:
        raise ValueError("Give timestamps, or start_sec < end_sec for a burst.")

    clean_ts: list[float] = []
    for ts in sorted({round(max(0.0, float(t)), 2) for t in timestamps}):
        clean_ts.append(ts)
        if len(clean_ts) >= 10:
            break

    # Shared cache: no re-download right after analyze_video_url.
    timings: dict[str, Any] = {}
    t_total = t0 = time.perf_counter()
    video_path, info = get_media(valid_url, 720)
    _tick(timings, "unduh_video", t0)
    timings["video_dari_cache"] = bool(info.get("_dari_cache"))
    t0 = time.perf_counter()
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open the video: {video_path}")

    frames_out: list[dict[str, Any]] = []
    duration_seconds = 0
    try:
        raw_fps = cap.get(cv2.CAP_PROP_FPS)
        fps = raw_fps if raw_fps and not math.isnan(raw_fps) and raw_fps > 0 else 25.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration_sec = (frame_count / fps) if frame_count > 0 else float(info.get("duration") or 0.0)
        duration_seconds = int(round(duration_sec))

        for ts in clean_ts:
            seek_sec = min(ts, max(0.0, duration_sec - 0.1)) if duration_sec > 0 else ts
            cap.set(cv2.CAP_PROP_POS_MSEC, seek_sec * 1000.0)
            ret, frame = cap.read()
            if ret and frame is not None:
                frames_out.append(
                    {
                        "waktu": format_timestamp(seek_sec),
                        "detik": round(seek_sec, 2),
                        "base64": frame_to_compressed_base64(
                            frame,
                            max_width=max_width,
                            quality=jpeg_quality,
                        ),
                    }
                )
    finally:
        cap.release()

    metadata: dict[str, Any] = {
        "url": valid_url,
        "durasi_detik": duration_seconds,
        **source_metadata(info),
    }
    _tick(timings, "ekstrak_frame", t0)
    _tick(timings, "total", t_total)
    _log_timing(valid_url, timings)
    return {
        "metadata": metadata,
        "frames": frames_out,
        "waktu_proses_detik": timings,
    }
