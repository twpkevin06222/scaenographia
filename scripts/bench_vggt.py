"""Measure VGGT peak VRAM and runtime, and find the largest chunk (keyframes per pass) that fits a
VRAM budget. Needs the GPU to itself: stop the vLLM server (or let it sleep) first.

    uv run python scripts/bench_vggt.py search --budget-gib 24 --size 1080x1920
    uv run python scripts/bench_vggt.py video third_party/vggt/examples/videos/room.mp4 --layout

`search` feeds synthetic frames of --size (portrait 1080x1920 is the worst case: VGGT crops it to
518x518 model input). `video` runs extract_frames + reconstruct like the worker does.
"""

import argparse
import json
import logging
import os
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from scaenographia.reconstruction import vggt_recon as vr


def trial(model, frames: list[Path]) -> tuple[float, float] | None:
    """(peak reserved GiB, seconds) for one pass, or None on out-of-memory."""
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    try:
        vr.run_chunk(model, frames)
    except torch.OutOfMemoryError:
        return None
    torch.cuda.synchronize()
    return torch.cuda.max_memory_reserved() / 2**30, time.perf_counter() - t


def search(budget_gib: float, size: str) -> None:
    w, h = map(int, size.split("x"))
    print(
        f"model input {vr.model_hw(w, h)} (h, w) for {w}x{h} frames; budget {budget_gib} GiB"
    )
    model = vr.load_model()
    tmp = Path(tempfile.mkdtemp(prefix="bench_vggt_"))
    rng = np.random.default_rng(0)
    pool = []
    for i in range(
        8
    ):  # content does not change memory; a few distinct frames are enough
        pool.append(tmp / f"{i}.jpg")
        Image.fromarray(rng.integers(0, 255, (h, w, 3), np.uint8)).save(pool[-1])
    results: dict[int, tuple[float, float] | None] = {}

    def fits(n: int) -> bool:
        results[n] = r = trial(model, [pool[i % len(pool)] for i in range(n)])
        print(
            f"  {n:4d} frames: "
            + ("OOM" if r is None else f"{r[0]:5.1f} GiB, {r[1]:5.1f} s")
        )
        return r is not None and r[0] <= budget_gib

    lo, hi = 0, 16
    while fits(hi):  # double until over budget, then bisect
        lo, hi = hi, hi * 2
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if fits(mid) else (lo, mid)
    shutil.rmtree(tmp)
    print(f"largest chunk within {budget_gib} GiB: {lo} frames -> {results[lo]}")


def video(path: Path, fps: float, layout: bool) -> None:
    from scaenographia.worker.models import models
    from scaenographia.worker.stages import STAGES

    data = Path(tempfile.mkdtemp(prefix="bench_vggt_video_"))
    os.environ["SCAENOGRAPHIA_DATA"] = str(data)
    pid = "b" * 32
    (data / pid / "inputs").mkdir(parents=True)
    shutil.copy(path, data / pid / "inputs" / f"video{path.suffix}")
    print(STAGES["extract_frames"](pid, {"fps": fps}))
    t = time.perf_counter()
    with models.stage("reconstruct", heavy=True):
        result = STAGES["reconstruct"](pid, {})
    print(json.dumps(result))
    print(
        f"reconstruct: {time.perf_counter() - t:.1f} s including model load, "
        f"peak allocated VRAM {models.peak_vram_mb['reconstruct'] / 1024:.2f} GiB; outputs in {data / pid / 'recon'}"
    )
    if layout:
        t = time.perf_counter()
        with models.stage("layout", heavy=True):
            result = STAGES["layout"](pid, {})
        print(json.dumps(result))
        print(
            f"layout: {time.perf_counter() - t:.1f} s including model load, "
            f"peak allocated VRAM {models.peak_vram_mb['layout'] / 1024:.2f} GiB"
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("search")
    s.add_argument("--budget-gib", type=float, default=24)
    s.add_argument("--size", default="1080x1920", help="frame WxH")
    v = sub.add_parser("video")
    v.add_argument("path", type=Path)
    v.add_argument("--fps", type=float, default=2)
    v.add_argument(
        "--layout", action="store_true", help="also run the SpatialLM layout stage"
    )
    a = p.parse_args()
    search(a.budget_gib, a.size) if a.cmd == "search" else video(
        a.path, a.fps, a.layout
    )
