"""Run one render job (render/backends) in this env:
    envs/render/.venv/bin/python envs/render/run.py job.json
Loads the backend's pipeline, generates, saves job["out"], unloads, and prints one JSON line
with load/run seconds and peak VRAM. The main env's render_concept stage calls it with the
vLLM server asleep. Weights come from checkpoints/hf (HF_HOME)."""

import gc
import importlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("HF_HOME", str(ROOT / "checkpoints/hf"))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch

from scaenographia.render.backends import available


def main(path: str) -> None:
    job = json.loads(Path(path).read_text())
    backend = importlib.import_module(f"scaenographia.render.backends.{job['backend']}")
    t0 = time.time()
    if not available(job["backend"]):  # never download mid-render: tens of GB, unasked
        repos = " ".join(backend.MODELS)
        sys.exit(
            f"{job['backend']}: model not downloaded. Fetch it with\n"
            f"  HF_HOME=checkpoints/hf uv run --project envs/render hf download {repos}"
        )
    pipe = backend.load()
    t1 = time.time()
    image = backend.run(pipe, job)
    t2 = time.time()
    image.save(job["out"])
    del pipe
    gc.collect()
    torch.cuda.empty_cache()
    peak = (
        torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else 0.0
    )
    report = {
        "load_s": round(t1 - t0, 1),
        "run_s": round(t2 - t1, 1),
        "peak_vram_mb": round(peak),
    }
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
