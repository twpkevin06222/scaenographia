"""Image -> 3D with TRELLIS.2, run as a subprocess in its own env (envs/trellis2): its CUDA
extensions and DINOv3's newer transformers don't fit the main env. File in, GLB out."""

import json
import os
import subprocess
from pathlib import Path

from scaenographia.objects.catalog import ROOT
from scaenographia.render.backends import snapshot, weights_cached

ENV = ROOT / "envs/trellis2"
MODEL = "microsoft/TRELLIS.2-4B"


class GenerateError(RuntimeError):
    pass


def missing_weights() -> list[tuple[str, list[str]]]:
    """(repo, files to fetch, [] for all) that TRELLIS.2 would download on its first run: every
    checkpoint its pipeline.json names (one borrowed from another repo) and its DINOv3 encoder."""
    snap = snapshot(MODEL)
    if snap is None or not (snap / "pipeline.json").exists():
        return [(MODEL, [])]
    pipeline = json.loads((snap / "pipeline.json").read_text())["args"]
    missing: dict[str, list[str]] = {}
    for path in pipeline["models"].values():
        borrowed, sep, rest = path.partition(
            "/ckpts/"
        )  # "org/repo/ckpts/x": another repo's
        repo, rel = (borrowed, f"ckpts/{rest}") if sep else (MODEL, path)
        found = snapshot(repo)
        if found is None or not all(
            (found / f"{rel}{ext}").exists() for ext in (".json", ".safetensors")
        ):
            missing.setdefault(repo, []).append(f"{rel}.*")
    encoder = pipeline["image_cond_model"]["args"]["model_name"]
    if not weights_cached(encoder):
        missing[encoder] = []
    return [
        (repo, [] if repo in (MODEL, encoder) else files)
        for repo, files in missing.items()
    ]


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
    if (
        missing := missing_weights()
    ):  # never download mid-job: gigabytes, and DINOv3 is gated
        fetch = "\n".join(
            f"  HF_HOME=checkpoints/hf uv run --project envs/trellis2 hf download {repo}"
            + "".join(f" --include '{f}'" for f in files)
            for repo, files in missing
        )
        raise GenerateError(
            "TRELLIS.2 weights are not downloaded. Fetch them first (DINOv3 is gated: accept "
            f"its terms on Hugging Face and run `hf auth login`):\n{fetch}"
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
