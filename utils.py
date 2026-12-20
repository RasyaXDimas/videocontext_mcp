"""Utility helpers for Video-to-Context MCP Server."""

from __future__ import annotations

import base64
import io
import re
from urllib.parse import urlparse

import cv2
import numpy as np
import torch
from PIL import Image


def format_timestamp(seconds: float) -> str:
    """Format seconds into MM:SS (or HH:MM:SS when >= 3600 seconds)."""
    total_seconds = max(0, int(float(seconds)))
    if total_seconds >= 3600:
        hours, rem = divmod(total_seconds, 3600)
        minutes, secs = divmod(rem, 60)
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    minutes, secs = divmod(total_seconds, 60)
    return f"{minutes:02d}:{secs:02d}"


def clean_text(text: str | None) -> str:
    """Collapse repeated whitespace and strip surrounding spaces."""
    if not text:
        return ""
    return re.sub(r"\s+", " ", str(text)).strip()


def validate_video_url(url: str) -> str:
    """Validate that url is an HTTP/HTTPS URL with a non-empty network host."""
    cleaned = (url or "").strip()
    if not cleaned:
        raise ValueError("URL video tidak boleh kosong.")
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"URL video tidak valid (harus http/https): {url!r}")
    return cleaned


def frame_to_compressed_base64(
    frame_bgr: np.ndarray,
    max_width: int = 512,
    quality: int = 65,
) -> str:
    """Convert an OpenCV BGR frame into a compressed JPEG Base64 data URI."""
    if frame_bgr is None or frame_bgr.size == 0:
        raise ValueError("Frame gambar kosong dan tidak dapat dikonversi ke Base64.")

    rgb_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb_frame)

    if max_width > 0 and image.width > max_width:
        target_height = max(1, int(round(image.height * (max_width / image.width))))
        image = image.resize((max_width, target_height), Image.Resampling.LANCZOS)

    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality, optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def get_device() -> str:
    """Return 'cuda' if a CUDA GPU is available, otherwise 'cpu'."""
    return "cuda" if torch.cuda.is_available() else "cpu"
