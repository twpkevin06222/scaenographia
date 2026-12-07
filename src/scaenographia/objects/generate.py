"""Image -> 3D with TRELLIS.2, run as a subprocess in its own env (envs/trellis2): its CUDA
extensions and DINOv3's newer transformers don't fit the main env. File in, GLB out."""

import json
import os
import subprocess
from pathlib import Path

from scaenographia.objects.catalog import ROOT

ENV = ROOT / "envs/trellis2"
MODEL = "microsoft/TRELLIS.2-4B"


class GenerateError(RuntimeError):
    pass


def python() -> Path:
    return Path(os.environ.get("TRELLIS2_PYTHON", ENV / ".venv/bin/python"))


def generate(
    cutout: Path, out: Path, seed: int = 0, faces: int = 60_000, timeout: int = 900
) -> dict[str, object]:
    """Run TRELLIS.2 on an RGBA cutout; returns its report (times, peak VRAM, seed)."""
    exe = python()
    if not exe.exists():
        raise GenerateError(
            f"TRELLIS.2 env missing at {ENV}: run envs/trellis2/prepare_sources.sh, then uv sync there"
        )
    cmd = [str(exe), str(ENV / "run.py"), "--image", str(cutout), "--out", str(out), "--seed", str(seed),
           "--faces", str(faces)]  # fmt: skip
    try:
        done = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, check=True
        )
    except subprocess.CalledProcessError as e:
        tail = "\n".join((e.stderr or "").strip().splitlines()[-15:])
        raise GenerateError(f"TRELLIS.2 failed:\n{tail}") from e
    except subprocess.TimeoutExpired as e:
        raise GenerateError(f"TRELLIS.2 took longer than {timeout} s") from e
    lines = [ln for ln in done.stdout.splitlines() if ln.startswith("{")]
    if not lines or not out.exists():
        raise GenerateError(f"TRELLIS.2 wrote no model:\n{done.stdout[-2000:]}")
    return json.loads(lines[-1]) | {"model": MODEL}
