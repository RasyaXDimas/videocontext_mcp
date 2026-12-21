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
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import uvicorn

PROJECT_ROOT = str(Path(__file__).resolve().parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

load_dotenv(Path(__file__).with_name(".env"))

try:
    from mcp.server.mcpserver import MCPServer
    from mcp.server.transport_security import TransportSecuritySettings
except ImportError:  # Fallback for MCP SDK v1.x
    from mcp.server.fastmcp import FastMCP as MCPServer
    TransportSecuritySettings = None
import mcp.types as mcp_types

from utils import get_device
from video_pipeline import (
    agent_view,
    analyze_video_url as run_video_pipeline,
    extract_frames_at_timestamps as run_extract_frames,
    fit_to_budget,
    report_dir,
    report_tool,
    transcript_tool,
)

mcp = MCPServer("video-to-context-mcp")


def _build_contents(
    summary: dict[str, Any], frames: list[dict[str, Any]]
) -> list[mcp_types.TextContent | mcp_types.ImageContent]:
    """JSON summary, then each image preceded by a label so the agent can map image -> timestamp."""
    contents: list[mcp_types.TextContent | mcp_types.ImageContent] = [
        mcp_types.TextContent(type="text", text=json.dumps(summary, ensure_ascii=False))
    ]
    for f in frames:
        uri = f.get("base64", "")
        raw_b64 = uri.split(",", 1)[1] if "," in uri else uri
        if raw_b64:
            if f.get("jenis") == "contact_sheet":
                label = f"Contact sheet adegan {f.get('waktu', '')} (waktu tertulis di tiap kotak):"
            else:
                label = f"Frame {f.get('waktu', '')} (detik {f.get('detik', '')}):"
            contents.append(mcp_types.TextContent(type="text", text=label))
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
    start_sec: float | None = None,
    end_sec: float | None = None,
    token_budget: int | None = None,
    refresh: bool = False,
) -> list[mcp_types.TextContent | mcp_types.ImageContent]:
    """Analyze a video from a URL (YouTube, X, Instagram, TikTok, public MP4) or a local video file
    into context for an agent.

    Result: source metadata (title, description, date, tags, chapters, links), then a
    time-ordered 'timeline'; each scene contains 'detik' (seconds), 'teks_layar' (on-screen text, OCR),
    'deskripsi_visual' (scene description), and the 'ucapan' (speech) heard during that scene. Long videos
    instead get 'bab' (chapters with verbatim key sentences) and 'kutipan_kunci' (key quotes); read
    more with get_transcript_range / search_transcript. The transcript uses
    platform subtitles when available, otherwise Whisper. Images: contact sheets showing every scene
    (timestamp printed on each tile) plus a few large detail frames. To see detail at a specific second,
    call extract_video_frames with the 'detik' value (the video is already cached).

    Args:
        url: Video URL (YouTube, X, Instagram, TikTok, or a public MP4 link), or an absolute path to a
            local video file (mp4, mkv, mov, webm, ...) or to a folder holding one video. A .srt/.vtt
            with the same name next to a local file is used instead of Whisper.
        language: Optional ISO-639-1 language code for Whisper (e.g. "id", "en"), or None for auto-detection.
        task: Whisper task: "transcribe" (default) or "translate" (translate to English).
        whisper_model: Override the Whisper model (e.g. "small", "medium", "turbo").
        scene_threshold: Override the OpenCV frame-difference threshold (default 22.0).
        periodic_interval_sec: Periodic sampling interval in seconds (default 2.0) to catch gradual animations.
        max_keyframes: Maximum number of large detail frames (default 6, grows for long videos); timestamped contact sheets covering every scene are attached on top.
        start_sec: Analyze only from this second (with end_sec: one part of a long video, much faster).
            All times in the result stay in source-video time.
        end_sec: Analyze only up to this second (default: the end).
        token_budget: Approximate token limit for the whole reply (text + images), e.g. 8000. The reply
            is trimmed to fit (fewer images first, then shorter speech); see 'anggaran_token'.
        refresh: True = ignore the archive and re-analyze. Default False: a previous analysis
            for the same URL + parameters is returned instantly from the archive (kept even if the link goes dead).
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
        start_sec=start_sec,
        end_sec=end_sec,
        refresh=refresh,
    )
    view, images = agent_view(result), result.get("lampiran_gambar", [])
    if token_budget:
        view, images = fit_to_budget(view, images, token_budget)
    return _build_contents(view, images)


@mcp.tool()
async def get_transcript_range(url: str, start_sec: float, end_sec: float) -> str:
    """Verbatim transcript lines ([hh:mm:ss] text) between two times of a video already analyzed with
    analyze_video_url. Long videos only get chapter excerpts ('bab'); use this to read a chapter in full.

    Args:
        url: The same video URL or file path given to analyze_video_url.
        start_sec: Start time in seconds (e.g. a chapter's 'mulai').
        end_sec: End time in seconds. Long ranges are cut on a line and end with
            '[... dipotong; lanjutkan dengan start_sec=X]': call again from X to read on.
    """
    result = await asyncio.to_thread(transcript_tool, url, start=start_sec, end=end_sec)
    return json.dumps(result, ensure_ascii=False, indent=1)


@mcp.tool()
async def search_transcript(url: str, query: str, top_k: int = 6) -> str:
    """Semantic + keyword search over the full transcript of a video already analyzed with analyze_video_url.
    Returns the best-matching passages with timestamps (any language). Use it before concluding that
    something was not said in a long video.

    Args:
        url: The same video URL or file path given to analyze_video_url.
        query: What to look for, as a question or phrase.
        top_k: Number of passages to return (default 6).
    """
    result = await asyncio.to_thread(transcript_tool, url, query=query, top_k=top_k)
    return json.dumps(result, ensure_ascii=False, indent=1)


@mcp.tool()
async def extract_video_frames(
    url: str,
    timestamps: list[float] | None = None,
    max_width: int = 960,
    start_sec: float | None = None,
    end_sec: float | None = None,
    count: int = 6,
) -> list[mcp_types.TextContent | mcp_types.ImageContent]:
    """Grab sharp image frames (up to 720p) from a video URL or local file without running Whisper or
    captioning: at given seconds (to read chart numbers, code or slides), or as a burst of `count`
    evenly spaced frames between start_sec and end_sec (to follow motion, animation or scrolling).

    Args:
        url: Video URL, or absolute path of a local video file.
        timestamps: List of times in seconds (maximum 10), e.g. [8.0, 9.5, 11.8].
        max_width: Maximum width of the output JPEG image in pixels (default 960).
        start_sec: Burst start, used when timestamps is empty.
        end_sec: Burst end.
        count: Frames in the burst (2-10, default 6).
    """
    result = await asyncio.to_thread(
        run_extract_frames,
        url,
        timestamps,
        max_width=max_width,
        start_sec=start_sec,
        end_sec=end_sec,
        count=count,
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


@mcp.tool()
async def make_video_report(url: str, chapters: list[dict[str, str]] | None = None, refresh: bool = False) -> str:
    """Write a minimal, self-contained HTML recap of a video for a human reader: each chapter with
    its summary, a collage of its scenes (click a frame for its on-screen text, visual description
    and the speech during it), and the full transcript with minute timestamps, to the end of the
    video. Print it from a browser to get a PDF. Analyzes the video first if it is not archived.

    Returns the file path, the HTTP path (in HTTP mode) and the chapter list. Without `chapters`,
    each chapter shows verbatim key sentences. For a better recap, call again with `chapters`:
    one {"judul": title, "ringkasan": your summary} per chapter, in the returned order.

    Args:
        url: Video URL or file path (the same one given to analyze_video_url).
        chapters: Optional titles and summaries you wrote, one per chapter, in order.
        refresh: True = re-analyze the video instead of using the archive.
    """
    result = await asyncio.to_thread(report_tool, url, chapters=chapters, refresh=refresh)
    return json.dumps(result, ensure_ascii=False, indent=1)


class AnalyzeRequest(BaseModel):
    """Request body for the REST endpoint /api/analyze."""

    url: str = Field(..., description="Video URL (YouTube, X, Instagram, TikTok, or a public MP4 link)")
    language: str | None = Field(default=None, description="Optional ISO-639-1 language code for Whisper (e.g. 'id', 'en')")
    task: str = Field(default="transcribe", description="Whisper task: 'transcribe' or 'translate'")
    whisper_model: str | None = Field(default=None, description="Override the Whisper model (e.g. 'small', 'medium', 'turbo')")
    scene_threshold: float | None = Field(default=None, description="Override the OpenCV frame-difference threshold")
    periodic_interval_sec: float | None = Field(default=None, description="Periodic sampling interval in seconds (default 2.0)")
    max_keyframes: int | None = Field(default=None, ge=0, le=16, description="Maximum number of attached Base64 images")
    start_sec: float | None = Field(default=None, ge=0, description="Analyze only from this second")
    end_sec: float | None = Field(default=None, gt=0, description="Analyze only up to this second")
    refresh: bool = Field(default=False, description="True = ignore the result archive and re-analyze")


class FramesRequest(BaseModel):
    """Request body for the REST endpoint /api/frames."""

    url: str = Field(..., description="Video URL")
    timestamps: list[float] = Field(..., min_length=1, max_length=10, description="List of timestamps in seconds")
    max_width: int = Field(default=960, ge=128, le=1920, description="Maximum output image width")


def create_http_app() -> FastAPI:
    """Build the FastAPI app with REST endpoints and Streamable HTTP MCP at /mcp."""
    http_kwargs: dict[str, Any] = {"streamable_http_path": "/mcp"}
    if TransportSecuritySettings is not None:
        http_kwargs["transport_security"] = TransportSecuritySettings(
            enable_dns_rebinding_protection=False
        )

    mcp_app = mcp.streamable_http_app(**http_kwargs)

    @asynccontextmanager
    async def lifespan(_fastapi_app: FastAPI):
        # Serving over HTTP (also `uvicorn main:app`): local file paths only inside LOCAL_VIDEO_DIRS.
        os.environ["VIDEOCTX_HTTP_MODE"] = "1"
        session_manager = getattr(mcp, "session_manager", None)
        if session_manager is not None:
            async with session_manager.run():
                yield
        else:
            yield

    fastapi_app = FastAPI(
        title="Video-to-Context MCP Server",
        description="Visual context extraction (OpenCV + OCR + Florence-2) and audio transcription (Whisper) via MCP & REST API.",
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
            "caption_model": os.getenv("CAPTION_MODEL", "florence-community/Florence-2-base"),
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
                start_sec=payload.start_sec,
                end_sec=payload.end_sec,
                refresh=payload.refresh,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Failed to process video: {exc}") from exc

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
            raise HTTPException(status_code=500, detail=f"Failed to extract frames: {exc}") from exc

    fastapi_app.mount("/reports", StaticFiles(directory=report_dir()), name="reports")
    # Mount last so FastAPI routes (/health, /api/analyze, /docs) keep priority.
    fastapi_app.mount("/", mcp_app)
    return fastapi_app


app = create_http_app()


def main() -> None:
    """CLI entrypoint to run the MCP server in stdio or HTTP mode."""
    parser = argparse.ArgumentParser(description="Video-to-Context MCP Server")
    parser.add_argument(
        "--mode",
        choices=["stdio", "http"],
        default="stdio",
        help="Transport mode: 'stdio' (Claude Desktop) or 'http' (FastAPI + Streamable HTTP).",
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
