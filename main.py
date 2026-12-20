"""Dual-mode Video-to-Context MCP Server (stdio & Streamable HTTP + FastAPI)."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn

PROJECT_ROOT = str(Path(__file__).resolve().parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

load_dotenv(Path(__file__).with_name(".env"))

try:
    from mcp.server.mcpserver import MCPServer
    from mcp.server.transport_security import TransportSecuritySettings
except ImportError:  # Fallback untuk MCP SDK v1.x
    from mcp.server.fastmcp import FastMCP as MCPServer
    TransportSecuritySettings = None
import mcp.types as mcp_types

from utils import get_device
from video_pipeline import (
    analyze_video_url as run_video_pipeline,
    extract_frames_at_timestamps as run_extract_frames,
)

mcp = MCPServer("video-to-context-mcp")


def _build_contents(
    summary: dict[str, Any], frames: list[dict[str, Any]]
) -> list[mcp_types.TextContent | mcp_types.ImageContent]:
    """JSON summary, then each image preceded by a label so the agent can map image -> timestamp."""
    contents: list[mcp_types.TextContent | mcp_types.ImageContent] = [
        mcp_types.TextContent(type="text", text=json.dumps(summary, ensure_ascii=False, indent=2))
    ]
    for f in frames:
        uri = f.get("base64", "")
        raw_b64 = uri.split(",", 1)[1] if "," in uri else uri
        if raw_b64:
            contents.append(
                mcp_types.TextContent(type="text", text=f"Frame {f.get('waktu', '')} (detik {f.get('detik', '')}):")
            )
            contents.append(mcp_types.ImageContent(type="image", data=raw_b64, mimeType="image/jpeg"))
    return contents


@mcp.tool()
async def analyze_video_url(
    url: str,
    language: str | None = None,
    task: str = "transcribe",
    whisper_model: str | None = None,
    scene_threshold: float | None = None,
    periodic_interval_sec: float | None = None,
    max_keyframes: int | None = None,
    refresh: bool = False,
) -> list[mcp_types.TextContent | mcp_types.ImageContent]:
    """Analisis video dari URL (YouTube, X, Instagram, TikTok, MP4 publik) menjadi konteks untuk agent.

    Hasil: metadata sumber (judul, deskripsi, tanggal, tag, bab/chapter, tautan), lalu 'timeline'
    berurutan waktu; tiap adegan berisi 'detik', 'teks_layar' (OCR) atau 'deskripsi_visual', dan
    'ucapan' yang terdengar selama adegan itu. Transkrip memakai subtitle platform bila ada,
    selain itu Whisper. Keyframe dilampirkan sebagai gambar berlabel waktu. Untuk melihat detail
    pada detik tertentu, panggil extract_video_frames dengan nilai 'detik' (video sudah ter-cache).

    Args:
        url: URL video (YouTube, X, Instagram, TikTok, atau tautan MP4 publik).
        language: Kode bahasa ISO-639-1 opsional untuk Whisper (mis. "id", "en"), atau None untuk deteksi otomatis.
        task: Tugas Whisper: "transcribe" (default) atau "translate" (terjemahkan ke bahasa Inggris).
        whisper_model: Override model Whisper (mis. "small", "medium", "turbo").
        scene_threshold: Override ambang batas perbedaan frame OpenCV (default 22.0).
        periodic_interval_sec: Interval sampling berkala dalam detik (default 2.0) untuk menangkap animasi bertahap.
        max_keyframes: Maksimal lampiran keyframe gambar (default 8, bertambah untuk video panjang).
        refresh: True = abaikan arsip dan analisis ulang. Default False: hasil analisis sebelumnya
            untuk URL + parameter yang sama dikembalikan instan dari arsip (tetap ada walau link mati).
    """
    result = await asyncio.to_thread(
        run_video_pipeline,
        url,
        whisper_model=whisper_model,
        language=language,
        task=task,
        threshold=scene_threshold,
        periodic_interval_sec=periodic_interval_sec,
        max_base64_frames=max_keyframes,
        refresh=refresh,
    )

    keyframes = result.get("lampiran_gambar", [])
    summary_payload = {
        "metadata": result.get("metadata", {}),
        "audio_info": result.get("audio_info", {}),
        "timeline": result.get("timeline", []),
        "catatan_untuk_agent": result.get("catatan_untuk_agent", []),
        "waktu_proses_detik": result.get("waktu_proses_detik", {}),
    }
    return _build_contents(summary_payload, keyframes)


@mcp.tool()
async def extract_video_frames(
    url: str,
    timestamps: list[float],
    max_width: int = 960,
) -> list[mcp_types.TextContent | mcp_types.ImageContent]:
    """Ambil frame gambar tajam (hingga 720p) pada daftar timestamp tertentu (dalam detik) dari URL video tanpa menjalankan Whisper/BLIP. Cocok untuk memeriksa angka grafik, kode, atau slide secara mendetail pada detik tertentu.

    Args:
        url: URL video (YouTube, X, Instagram, TikTok, atau tautan MP4 publik).
        timestamps: Daftar waktu dalam detik (maksimal 10), misalnya [8.0, 9.5, 11.8].
        max_width: Lebar maksimum gambar JPEG output dalam piksel (default 960).
    """
    result = await asyncio.to_thread(
        run_extract_frames,
        url,
        timestamps,
        max_width=max_width,
    )
    frames = result.get("frames", [])
    summary_payload = {
        "metadata": result.get("metadata", {}),
        "extracted_timestamps": [
            {"waktu": f.get("waktu", ""), "detik": f.get("detik", 0.0)} for f in frames
        ],
        "waktu_proses_detik": result.get("waktu_proses_detik", {}),
    }
    return _build_contents(summary_payload, frames)


class AnalyzeRequest(BaseModel):
    """Request body untuk endpoint REST /api/analyze."""

    url: str = Field(..., description="URL video (YouTube, X, Instagram, TikTok, atau tautan MP4 publik)")
    language: str | None = Field(default=None, description="Kode bahasa ISO-639-1 opsional untuk Whisper (mis. 'id', 'en')")
    task: str = Field(default="transcribe", description="Tugas Whisper: 'transcribe' atau 'translate'")
    whisper_model: str | None = Field(default=None, description="Override model Whisper (mis. 'small', 'medium', 'turbo')")
    scene_threshold: float | None = Field(default=None, description="Override ambang batas perbedaan frame OpenCV")
    periodic_interval_sec: float | None = Field(default=None, description="Interval sampling berkala dalam detik (default 2.0)")
    max_keyframes: int | None = Field(default=None, ge=0, le=16, description="Maksimal lampiran gambar Base64")
    refresh: bool = Field(default=False, description="True = abaikan arsip hasil dan analisis ulang")


class FramesRequest(BaseModel):
    """Request body untuk endpoint REST /api/frames."""

    url: str = Field(..., description="URL video")
    timestamps: list[float] = Field(..., min_length=1, max_length=10, description="Daftar timestamp dalam detik")
    max_width: int = Field(default=960, ge=128, le=1920, description="Lebar maksimum gambar output")


def create_http_app() -> FastAPI:
    """Bangun aplikasi FastAPI lengkap dengan REST endpoints dan Streamable HTTP MCP di /mcp."""
    http_kwargs: dict[str, Any] = {"streamable_http_path": "/mcp"}
    if TransportSecuritySettings is not None:
        http_kwargs["transport_security"] = TransportSecuritySettings(
            enable_dns_rebinding_protection=False
        )

    mcp_app = mcp.streamable_http_app(**http_kwargs)

    @asynccontextmanager
    async def lifespan(_fastapi_app: FastAPI):
        session_manager = getattr(mcp, "session_manager", None)
        if session_manager is not None:
            async with session_manager.run():
                yield
        else:
            yield

    fastapi_app = FastAPI(
        title="Video-to-Context MCP Server",
        description="Ekstraksi konteks visual (OpenCV + BLIP) dan transkrip audio (Whisper) via MCP & REST API.",
        version="1.0.0",
        lifespan=lifespan,
    )

    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["Mcp-Session-Id"],
    )

    @fastapi_app.get("/health")
    def health_check() -> dict[str, str]:
        return {
            "status": "ok",
            "service": "video-to-context-mcp",
            "device": get_device(),
            "whisper_model": os.getenv("WHISPER_MODEL", "small"),
            "blip_model": os.getenv("BLIP_MODEL", "Salesforce/blip-image-captioning-base"),
        }

    @fastapi_app.post("/api/analyze")
    async def api_analyze(payload: AnalyzeRequest) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(
                run_video_pipeline,
                payload.url,
                whisper_model=payload.whisper_model,
                language=payload.language,
                task=payload.task,
                threshold=payload.scene_threshold,
                periodic_interval_sec=payload.periodic_interval_sec,
                max_base64_frames=payload.max_keyframes,
                refresh=payload.refresh,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Gagal memproses video: {exc}") from exc

    @fastapi_app.post("/api/frames")
    async def api_frames(payload: FramesRequest) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(
                run_extract_frames,
                payload.url,
                payload.timestamps,
                max_width=payload.max_width,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Gagal mengekstrak frame: {exc}") from exc

    # Mount terakhir agar route FastAPI (/health, /api/analyze, /docs) tetap diprioritaskan.
    fastapi_app.mount("/", mcp_app)
    return fastapi_app


app = create_http_app()


def main() -> None:
    """Entrypoint CLI untuk menjalankan MCP server dalam mode stdio atau HTTP."""
    parser = argparse.ArgumentParser(description="Video-to-Context MCP Server")
    parser.add_argument(
        "--mode",
        choices=["stdio", "http"],
        default="stdio",
        help="Transport mode: 'stdio' (Claude Desktop) atau 'http' (FastAPI + Streamable HTTP).",
    )
    parser.add_argument("--host", default=os.getenv("SERVER_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.getenv("SERVER_PORT", "8000")))
    args = parser.parse_args()

    if args.mode == "stdio":
        mcp.run()
    else:
        uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
