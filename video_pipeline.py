"""Video ingestion, OpenCV scene detection, BLIP captioning, and Whisper transcription pipeline."""

from __future__ import annotations

import bisect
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
from transformers import BlipForConditionalGeneration, BlipProcessor

from media_source import fetch_subtitles, get_media, load_result, save_result, source_metadata
from utils import (
    clean_text,
    format_timestamp,
    frame_to_compressed_base64,
    get_device,
    validate_video_url,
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
    """Thread-safe lazy cache for BLIP and Whisper models."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._blip_key: tuple[str, str] | None = None
        self._blip_processor: BlipProcessor | None = None
        self._blip_model: BlipForConditionalGeneration | None = None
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

    def get_blip(
        self, model_id: str | None = None
    ) -> tuple[BlipProcessor, BlipForConditionalGeneration, str]:
        """Load and cache the BLIP processor and captioning model."""
        chosen_id = model_id or _env_str("BLIP_MODEL", "Salesforce/blip-image-captioning-base")
        device = get_device()
        with self._lock:
            if self._blip_key != (chosen_id, device) or self._blip_model is None:
                processor = BlipProcessor.from_pretrained(chosen_id)
                load_kwargs: dict[str, Any] = {}
                if device == "cuda":
                    load_kwargs["dtype"] = torch.float16
                model = BlipForConditionalGeneration.from_pretrained(chosen_id, **load_kwargs)
                model = model.to(device)
                model.eval()
                self._blip_processor = processor
                self._blip_model = model
                self._blip_key = (chosen_id, device)
            assert self._blip_processor is not None and self._blip_model is not None
            return self._blip_processor, self._blip_model, device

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
                    chosen_name, device=device, compute_type="float16" if device == "cuda" else "int8"
                )
            return self._whisper_models[cache_key]


_MODEL_CACHE = ModelCache()


def _tick(t: dict[str, Any], key: str, start: float) -> None:
    """Accumulate elapsed seconds since `start` into t[key] (for waktu_proses_detik)."""
    t[key] = round(t.get(key, 0.0) + time.perf_counter() - start, 2)
_SAME_TEXT = "(sama dengan adegan sebelumnya)"


def preload_models(
    blip_model_id: str | None = None,
    whisper_model_name: str | None = None,
) -> dict[str, str]:
    """Warm up BLIP and Whisper models in memory."""
    device = get_device()
    chosen_blip = blip_model_id or _env_str("BLIP_MODEL", "Salesforce/blip-image-captioning-base")
    chosen_whisper = whisper_model_name or _env_str("WHISPER_MODEL", "base")
    _MODEL_CACHE.get_blip(chosen_blip)
    _MODEL_CACHE.get_whisper(chosen_whisper)
    _MODEL_CACHE.get_ocr()
    return {
        "device": device,
        "blip_model": chosen_blip,
        "whisper_model": chosen_whisper,
    }


def _caption_frame(frame_bgr: np.ndarray, blip_model_id: str | None = None) -> str:
    """Generate a concise English visual caption for a BGR frame using BLIP."""
    processor, model, device = _MODEL_CACHE.get_blip(blip_model_id)
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb)
    inputs = processor(images=pil_image, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.inference_mode():
        output_ids = model.generate(**inputs, max_new_tokens=50)
    caption = processor.decode(output_ids[0], skip_special_tokens=True)
    return clean_text(caption)


def _ocr_frame(frame_bgr: np.ndarray) -> str:
    """Read on-screen text with RapidOCR, grouped into reading-order lines joined by ' | '."""
    out = _MODEL_CACHE.get_ocr()(frame_bgr)
    if out.boxes is None or not out.txts:
        return ""
    min_conf = _env_float("OCR_MIN_CONFIDENCE", 0.5)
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
    blip_model_id: str | None = None,
) -> dict[str, Any]:
    """Detect keyframes via scene cuts + periodic sampling + final frame + text density, then caption & compress."""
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
    b64_limit = max_base64_frames if max_base64_frames is not None else _env_int("MAX_BASE64_FRAMES", 8)
    img_width = max_width if max_width is not None else _env_int("BASE64_MAX_WIDTH", 768)
    img_quality = jpeg_quality if jpeg_quality is not None else _env_int("BASE64_JPEG_QUALITY", 75)

    waktu: dict[str, Any] = {}
    t_scan = time.perf_counter()
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV tidak dapat membuka video: {video_path}")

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
                duration_estimate, b64_limit, _env_int("MAX_BASE64_FRAMES_CAP", 16), _env_float("IMAGE_EVERY_SEC", 60.0)
            )
        effective_periodic = base_periodic
        if periodic_interval_sec is None and base_periodic > 0 and duration_estimate > 60.0:
            effective_periodic = max(base_periodic, duration_estimate / max(1, scene_limit))

        prev_gray: np.ndarray | None = None
        last_selected_sec = -min_gap_sec
        last_timestamp_sec = 0.0
        last_frame_bgr: np.ndarray | None = None
        last_gray: np.ndarray | None = None
        frame_idx = 0

        while True:
            if not cap.grab():
                break

            if frame_idx % step == 0:
                ret, frame_bgr = cap.retrieve()
                if not ret or frame_bgr is None:
                    break

                timestamp_sec = frame_idx / fps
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

            frame_idx += 1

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
    _tick(waktu, "scan_frame", t_scan)
    waktu["kandidat_frame"] = len(candidates)

    selected_for_b64 = _select_priority_candidates(kept_scenes, b64_limit)
    attached_ts = {item[0] for item in selected_for_b64}

    kronologi_visual: list[dict[str, Any]] = []
    prev_text = ""
    for ts, _diff_score, text_score, frame_bgr, _gray, _is_opening in kept_scenes:
        scene: dict[str, Any] = {
            "waktu": format_timestamp(ts),
            "detik": round(ts, 1),
            "gambar_terlampir": ts in attached_ts,
        }
        t0 = time.perf_counter()
        screen_text = _ocr_frame(frame_bgr)
        _tick(waktu, "ocr", t0)
        waktu["jumlah_ocr"] = waktu.get("jumlah_ocr", 0) + 1
        if screen_text and kronologi_visual and screen_text == prev_text:
            scene["teks_layar"] = _SAME_TEXT  # saves tokens on static slides
        elif screen_text:
            scene["teks_layar"] = screen_text
        else:
            # BLIP is unreliable on slides/charts; only use it when there is no readable text.
            t0 = time.perf_counter()
            scene["deskripsi_visual"] = _caption_frame(frame_bgr, blip_model_id=blip_model_id) or "Adegan video."
            _tick(waktu, "caption_blip", t0)
            waktu["jumlah_blip"] = waktu.get("jumlah_blip", 0) + 1
        scene["skor_teks"] = round(text_score, 1)
        kronologi_visual.append(scene)
        prev_text = screen_text

    t0 = time.perf_counter()
    lampiran_gambar: list[dict[str, Any]] = []
    for ts, _diff_score, _text_score, frame_bgr, _gray, _is_opening in selected_for_b64:
        lampiran_gambar.append(
            {
                "waktu": format_timestamp(ts),
                "detik": round(ts, 1),
                "base64": frame_to_compressed_base64(
                    frame_bgr,
                    max_width=img_width,
                    quality=img_quality,
                ),
            }
        )

    _tick(waktu, "kompres_gambar", t0)
    return {
        "durasi_detik": duration_sec,
        "kronologi_visual": kronologi_visual,
        "lampiran_gambar": lampiran_gambar,
        "waktu": waktu,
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
            accepted.append({"start": float(seg.get("start", 0.0)), "end": float(seg.get("end", 0.0)), "text": text})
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

    waktu: dict[str, Any] = {}
    t0 = time.perf_counter()
    try:
        audio = _decode_audio_cached(audio_path)  # works on video files too (PyAV)
    except Exception:  # no audio stream / undecodable
        audio = None
    _tick(waktu, "decode_audio", t0)
    if audio is None or audio.size == 0:
        return {"text": "", "segments": [], "language": None, "accepted_segments": 0, "filtered_segments": 0, "status": "empty", "waktu": waktu}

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
            )
        else:
            segs, info = model.transcribe(
                audio,
                language=lang,
                task=chosen_task,
                vad_filter=use_vad,
                condition_on_previous_text=False,
            )
        segments = [
            {
                "start": sg.start,
                "end": sg.end,
                "text": sg.text,
                "avg_logprob": sg.avg_logprob,
                "no_speech_prob": sg.no_speech_prob,
                "compression_ratio": sg.compression_ratio,
            }
            for sg in segs
        ]
        _tick(waktu, "transkripsi", t_run)
        return {"segments": segments, "language": info.language, "text": " ".join(x["text"] for x in segments)}

    low_confidence = False
    if chosen_lang:
        result = run(chosen_lang)
        lang_method, lang_prob = "manual", None
    else:
        t0 = time.perf_counter()
        audio_probs = _detect_language(model, audio, use_vad)
        _tick(waktu, "deteksi_bahasa", t0)
        top_lang, lang_prob = max(audio_probs.items(), key=lambda kv: kv[1])
        confident = lang_prob >= _env_float("WHISPER_LANG_CONFIDENCE", 0.8)
        t0 = time.perf_counter()
        text_cands = [] if confident else _text_language_candidates(
            context_text() if callable(context_text) else context_text
        )
        if not confident:
            _tick(waktu, "tunggu_ocr_untuk_petunjuk_bahasa", t0)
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
        "waktu": waktu,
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
) -> dict[str, Any]:
    """Visual scenes (OCR/BLIP) and speech, merged into one timeline.

    Visual analysis runs in a worker thread while Whisper runs here (B2: total time ~= the slower
    of the two). Platform subtitles, when given, replace Whisper entirely.
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Fail video tidak ditemukan: {video_path}")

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
        if subtitles:
            audio_result = _subtitle_audio_result(subtitles)
            audio_result["waktu"] = {}
        else:
            audio_result = transcribe_audio_detailed(
                audio_path if audio_path and os.path.exists(audio_path) else video_path,
                model_name=whisper_model,
                language=language,
                task=task,
                context_text=context_text,
            )
        audio_waktu = audio_result.get("waktu") or {}
        _tick(audio_waktu, "total", t_audio)
        visual_result = visual_future.result()
        wall = time.perf_counter() - t_start

    vis_waktu = visual_result.get("waktu") or {}
    waktu_proses = {
        "total_analisis": round(wall, 2),
        "visual": vis_waktu,
        "audio": audio_waktu,
        "hemat_karena_paralel": round(max(0.0, vis_waktu.get("total", 0) + audio_waktu.get("total", 0) - wall), 2),
    }

    durasi_detik = visual_result["durasi_detik"]
    if durasi_detik <= 0 and duration_hint:
        durasi_detik = int(round(float(duration_hint)))

    scenes = visual_result["kronologi_visual"]
    metadata: dict[str, Any] = {"url": source_url, "durasi_detik": durasi_detik, "jumlah_adegan": len(scenes)}
    metadata.update(meta)

    sources = {"subtitle_manual": "subtitle platform (manual)", "subtitle_auto": "subtitle otomatis platform"}
    return {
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
        },
        "timeline": _build_timeline(scenes, audio_result.get("segments") or []),
        "lampiran_gambar": visual_result["lampiran_gambar"],
        "catatan_untuk_agent": _agent_notes(audio_result, scenes),
        "waktu_proses_detik": waktu_proses,
    }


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


def _agent_notes(audio_result: dict[str, Any], scenes: list[dict[str, Any]]) -> list[str]:
    """Short reliability hints so the consuming agent knows what to trust."""
    notes = [
        "timeline: tiap adegan berisi teks_layar (OCR) dan ucapan yang terdengar sejak adegan itu muncul sampai adegan berikutnya.",
        "Gambar terlampir dan teks_layar (OCR) adalah sumber paling andal; teks_layar bisa salah eja, cek gambarnya.",
        "Untuk detail di antara adegan (angka grafik yang beranimasi, kode, slide), panggil extract_video_frames dengan nilai 'detik'.",
    ]
    if any("deskripsi_visual" in s for s in scenes):
        notes.append("deskripsi_visual adalah caption otomatis BLIP dan sering keliru; jangan dijadikan fakta tanpa melihat gambar.")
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
    refresh: bool = False,
) -> dict[str, Any]:
    """Analyze a video URL. Results are archived on disk permanently (small: JSON + keyframes),
    so repeat calls, new sessions, server restarts, and even dead links get the result back
    instantly without the (large, short-lived) video file. refresh=True forces a re-analysis.
    """
    valid_url = validate_video_url(url)
    params = {k: v for k, v in locals().items() if k not in ("url", "valid_url", "refresh")}
    key = valid_url + "|" + repr(sorted(params.items()))
    t_total = time.perf_counter()
    if not refresh:
        archived = load_result(key)
        if archived is not None:
            original = archived.get("waktu_proses_detik")
            archived["waktu_proses_detik"] = {
                "sumber": "arsip (tanpa analisis ulang)",
                "total": round(time.perf_counter() - t_total, 3),
                "analisis_asli": original,
            }
            _log_timing(valid_url, archived["waktu_proses_detik"])
            return archived

    pre: dict[str, Any] = {}
    t0 = time.perf_counter()
    video_path, info = get_media(valid_url, _env_int("MAX_VIDEO_HEIGHT", 720))
    _tick(pre, "unduh_video", t0)
    pre["video_dari_cache"] = bool(info.get("_dari_cache"))
    t0 = time.perf_counter()
    subtitles = fetch_subtitles(info, language=language, task=task)
    use_subs = os.getenv("USE_PLATFORM_SUBTITLES", "1").strip() != "0"
    if use_subs and subtitles is None and not language and not info.get("language") and (
        info.get("subtitles") or info.get("automatic_captions")
    ):
        # Platform didn't say which language is spoken: ask Whisper (one ~1 s LID pass), retry.
        spoken = _spoken_language(video_path, whisper_model)
        if spoken:
            subtitles = fetch_subtitles(info, language=spoken, task=task)
    _tick(pre, "cari_subtitle", t0)
    result = analyze_video_file(
        video_path=video_path,
        source_url=valid_url,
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
        duration_hint=info.get("duration"),
        source_metadata=source_metadata(info),
        subtitles=subtitles,
    )
    result["metadata"]["dianalisis_pada"] = time.strftime("%Y-%m-%d %H:%M")
    result["waktu_proses_detik"] = {
        "sumber": "analisis baru",
        "total": round(time.perf_counter() - t_total, 2),
        **pre,
        **result.get("waktu_proses_detik", {}),
    }
    save_result(key, result)
    _log_timing(valid_url, result["waktu_proses_detik"])
    return result


def _log_timing(url: str, waktu: dict[str, Any]) -> None:
    """One JSON line per call on stderr (safe for MCP stdio; shows in the client's MCP log)."""
    import json
    import sys

    print(f"[video-to-context] {url} waktu_proses_detik={json.dumps(waktu, ensure_ascii=False)}", file=sys.stderr, flush=True)


def extract_frames_at_timestamps(
    url: str,
    timestamps: list[float],
    max_width: int = 960,
    jpeg_quality: int = 80,
) -> dict[str, Any]:
    """Download video from URL and extract sharp frames at specific timestamps (seconds)."""
    valid_url = validate_video_url(url)
    if not timestamps:
        raise ValueError("Daftar timestamps tidak boleh kosong.")

    clean_ts: list[float] = []
    for ts in sorted({round(max(0.0, float(t)), 1) for t in timestamps}):
        clean_ts.append(ts)
        if len(clean_ts) >= 10:
            break

    # Shared cache: no re-download right after analyze_video_url.
    waktu: dict[str, Any] = {}
    t_total = t0 = time.perf_counter()
    video_path, info = get_media(valid_url, 720)
    _tick(waktu, "unduh_video", t0)
    waktu["video_dari_cache"] = bool(info.get("_dari_cache"))
    t0 = time.perf_counter()
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV tidak dapat membuka video: {video_path}")

    frames_out: list[dict[str, Any]] = []
    durasi_detik = 0
    try:
        raw_fps = cap.get(cv2.CAP_PROP_FPS)
        fps = raw_fps if raw_fps and not math.isnan(raw_fps) and raw_fps > 0 else 25.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration_sec = (frame_count / fps) if frame_count > 0 else float(info.get("duration") or 0.0)
        durasi_detik = int(round(duration_sec))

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
        "durasi_detik": durasi_detik,
        **source_metadata(info),
    }
    _tick(waktu, "ekstrak_frame", t0)
    _tick(waktu, "total", t_total)
    _log_timing(valid_url, waktu)
    return {
        "metadata": metadata,
        "frames": frames_out,
        "waktu_proses_detik": waktu,
    }
