"""Stage registry: name -> callable(project_id, params) -> JSON-able result.

Stages are pure: they read data/<project_id>/ inputs and write outputs there.
"""

import json
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from scaenographia.reconstruction import vggt_recon
from scaenographia.scene import Scene
from scaenographia.storage import find_input, project_dir
from scaenographia.worker.models import models
from scaenographia.worker.progress import report

Stage = Callable[[str, dict[str, Any]], Any]
STAGES: dict[str, Stage] = {}
HEAVY_STAGES: set[str] = set()  # big GPU models: the vLLM server sleeps while these run

# shortcut: stub reads the test fixture, replace when real vectorization lands.
FIXTURE = (
    Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "simple_apartment.json"
)


def stage(name: str, heavy: bool = False) -> Callable[[Stage], Stage]:
    def register(fn: Stage) -> Stage:
        STAGES[name] = fn
        if heavy:
            HEAVY_STAGES.add(name)
        return fn

    return register


def _require_input(project_id: str, stem: str) -> Path:
    path = find_input(project_id, stem)
    if path is None:
        raise FileNotFoundError(f"no {stem} uploaded for project {project_id}")
    return path


@stage("vectorize_floorplan")
def vectorize_floorplan(project_id: str, params: dict[str, Any]) -> dict[str, Any]:
    _require_input(project_id, "floorplan")
    scene = Scene.model_validate_json(FIXTURE.read_text())
    out = project_dir(project_id) / "scene" / "scene.json"
    out.write_text(scene.model_dump_json(indent=2))
    return {"stub": True, "scene": str(out.relative_to(project_dir(project_id)))}


def sharpness(path: Path) -> float:
    """Variance of the 4-neighbour Laplacian of the greyscale image; low means blurry."""
    g = np.asarray(Image.open(path).convert("L"), dtype=np.float32)
    lap = g[1:-1, :-2] + g[1:-1, 2:] + g[:-2, 1:-1] + g[2:, 1:-1] - 4 * g[1:-1, 1:-1]
    return float(lap.var())


@stage("extract_frames")
def extract_frames(project_id: str, params: dict[str, Any]) -> dict[str, Any]:
    """Sample the video at `fps` (default 2), then drop frames whose sharpness is below
    `min_sharpness_ratio` (default 0.5) of the median: relative, so it works at any resolution."""
    video = _require_input(project_id, "video")
    fps = float(params.get("fps", 2))
    ratio = float(params.get("min_sharpness_ratio", 0.5))
    frames_dir = project_dir(project_id) / "frames"
    shutil.rmtree(frames_dir, ignore_errors=True)  # rerunning replaces earlier frames
    frames_dir.mkdir(parents=True)

    report(0.0, "ffmpeg")
    subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(video),
         "-vf", f"fps={fps}", "-q:v", "2", str(frames_dir / "%06d.jpg")],
        check=True,
    )  # fmt: skip
    paths = sorted(frames_dir.glob("*.jpg"))
    if not paths:
        raise RuntimeError(f"ffmpeg produced no frames from {video.name}")

    scores = []
    for i, p in enumerate(paths):
        scores.append(sharpness(p))
        report(0.5 + 0.5 * (i + 1) / len(paths), "blur filter")
    threshold = ratio * float(np.median(scores))

    kept, dropped = [], []
    for i, (p, s) in enumerate(zip(paths, scores, strict=True)):
        entry = {"file": p.name, "t": i / fps, "sharpness": s}
        if s >= threshold:
            kept.append(entry)
        else:
            dropped.append(entry)
            p.unlink()
    index = {"fps": fps, "threshold": threshold, "frames": kept, "dropped": dropped}
    (frames_dir / "index.json").write_text(json.dumps(index, indent=2))
    return {"kept": len(kept), "dropped": len(dropped)}


def _stub(name: str, heavy: bool = False) -> Stage:
    def run(project_id: str, params: dict[str, Any]) -> dict[str, Any]:
        project_dir(project_id)  # still reject bad ids
        return {"stub": True, "stage": name}

    return stage(name, heavy)(run)


@stage("reconstruct", heavy=True)
def reconstruct(project_id: str, params: dict[str, Any]) -> dict[str, Any]:
    """Keyframes -> recon/poses.json (COLMAP-style) + recon/points.ply, with VGGT.
    Params: chunk_size, overlap, conf_percentile (default 50), max_points (default 2,000,000)."""
    root = project_dir(project_id)
    index_path = root / "frames" / "index.json"
    if not index_path.exists():
        raise FileNotFoundError(
            f"no keyframes for project {project_id}: run extract_frames first"
        )
    frames = json.loads(index_path.read_text())["frames"]
    paths = [root / "frames" / f["file"] for f in frames]
    if len(paths) < 2:
        raise ValueError(f"VGGT needs at least 2 keyframes, got {len(paths)}")
    chunk = int(params.get("chunk_size", vggt_recon.DEFAULT_CHUNK))
    overlap = int(params.get("overlap", vggt_recon.DEFAULT_OVERLAP))

    model = models.get("vggt", vggt_recon.load_model)
    result = vggt_recon.reconstruct(
        paths, lambda p: vggt_recon.run_chunk(model, p), chunk, overlap,
        lambda p, m: report(0.9 * p, m),
    )  # fmt: skip

    report(0.9, "writing outputs")
    out = root / "recon"
    out.mkdir(exist_ok=True)
    sizes = [Image.open(p).size for p in paths]
    vggt_recon.write_poses(
        out / "poses.json", [p.name for p in paths], sizes,
        result["extrinsics"], result["intrinsics"],
        {"model": vggt_recon.checkpoint(), "chunk_size": chunk, "overlap": overlap},
    )  # fmt: skip
    xyz, rgb = vggt_recon.select_points(
        result,
        float(params.get("conf_percentile", 50)),
        int(params.get("max_points", 2_000_000)),
    )
    vggt_recon.write_ply(out / "points.ply", xyz, rgb)
    return {
        "frames": len(paths),
        "points": len(xyz),
        "poses": "recon/poses.json",
        "cloud": "recon/points.ply",
    }


_stub("layout", heavy=True)
_stub("register")
