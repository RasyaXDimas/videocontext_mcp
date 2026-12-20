"""Compare ways to sample frames every 0.5 s (the visual scan bottleneck).

python eval/bench_decode.py VIDEO_PATH [SECONDS_LIMIT]
"""

import subprocess
import sys
import time

import av
import cv2
import numpy as np

path = sys.argv[1]
limit = float(sys.argv[2]) if len(sys.argv) > 2 else 0  # 0 = whole video
STEP = 0.5


def bench(name, fn):
    t0 = time.perf_counter()
    try:
        n = fn()
        print(f"{name:<38} {time.perf_counter() - t0:7.1f} s  samples={n}", flush=True)
    except Exception as exc:
        print(f"{name:<38} FAILED: {str(exc)[:150]}", flush=True)


def opencv_grab():  # current pipeline
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step, i, n = max(1, round(fps * STEP)), 0, 0
    while cap.grab():
        if i % step == 0:
            ok, f = cap.retrieve()
            cv2.resize(f, (320, 180))
            n += 1
        i += 1
        if limit and i / fps >= limit:
            break
    return n


def ffmpeg_pipe(extra_in=(), vf="fps=2,scale=320:180"):
    def run():
        cmd = ["ffmpeg", "-v", "error", *extra_in]
        if limit:
            cmd += ["-t", str(limit)]
        cmd += ["-i", path, "-vf", vf, "-pix_fmt", "gray", "-f", "rawvideo", "-"]
        out = subprocess.run(cmd, capture_output=True, check=True).stdout
        return len(out) // (320 * 180)
    return run


def pyav(skip_nonkey=False):
    def run():
        with av.open(path) as c:
            s = c.streams.video[0]
            s.thread_type = "AUTO"
            if skip_nonkey:
                s.codec_context.skip_frame = "NONKEY"
            nxt, n = 0.0, 0
            for f in c.decode(s):
                t = float(f.pts * s.time_base)
                if limit and t >= limit:
                    break
                if t >= nxt:
                    f.to_ndarray(width=320, height=180, format="gray")
                    n += 1
                    nxt = t + STEP
            return n
    return run


def torchcodec_cuda():
    from torchcodec.decoders import VideoDecoder

    dec = VideoDecoder(path, device="cuda")
    end = limit or dec.metadata.duration_seconds
    times = [t * STEP for t in range(int(end / STEP))]
    n = 0
    for i in range(0, len(times), 64):
        dec.get_frames_played_at(times[i:i + 64])
        n += len(times[i:i + 64])
    return n


modes = sys.argv[3].split(",") if len(sys.argv) > 3 else ["base", "fast", "gpu"]
if "base" in modes:
    bench("opencv grab every frame (current)", opencv_grab)
    bench("pyav keyframes only (reference)", pyav(skip_nonkey=True))
if "fast" in modes:
    bench("ffmpeg skip_loop_filter", ffmpeg_pipe(("-skip_loop_filter", "all")))
    bench("ffmpeg skip nonref", ffmpeg_pipe(("-skip_frame", "nonref")))
    bench("ffmpeg skip loopfilter+nonref", ffmpeg_pipe(("-skip_loop_filter", "all", "-skip_frame", "nonref")))
if "gpu" in modes:
    bench("torchcodec cuda (NVDEC)", torchcodec_cuda)
