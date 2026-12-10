"""Diffusion backends. Each module defines MODELS (Hugging Face repo ids), DEFAULTS (strengths and
steps), load() -> pipeline and run(pipeline, job) -> PIL image. They import torch and diffusers,
so only envs/render (envs/render/run.py) imports them; the main env uses the names and
defaults here, which import nothing heavy."""

import json
import os
from pathlib import Path
from typing import TypedDict

ROOT = Path(__file__).resolve().parents[4]


class Job(TypedDict):
    backend: str
    prompt: str
    negative_prompt: str
    seed: int
    width: int
    height: int
    strengths: dict[str, float | str]
    beauty: str  # image paths
    depth: str
    edges: str
    reference: str | None
    out: str


# name -> (repo ids, licence, defaults). Never FLUX.2 [dev] or [klein] 9B: non-commercial.
BACKENDS: dict[str, tuple[tuple[str, ...], str, dict[str, float | str]]] = {
    "qwen_edit": (
        ("Qwen/Qwen-Image-Edit-2511",),
        "Apache-2.0",
        {"steps": 40, "true_cfg_scale": 4.0, "control": "depth"},
    ),
    "qwen_controlnet": (
        ("Qwen/Qwen-Image", "InstantX/Qwen-Image-ControlNet-Union"),
        "Apache-2.0",
        {
            "steps": 30,
            "true_cfg_scale": 4.0,
            "depth": 0.8,
            "canny": 0.6,
            "control_end": 0.9,
        },
    ),
    "flux2_klein4b": (
        ("black-forest-labs/FLUX.2-klein-4B",),
        "Apache-2.0",
        {"steps": 4, "guidance_scale": 1.0},
    ),
}


def strengths(backend: str, given: dict[str, float | str]) -> dict[str, float | str]:
    """The backend's defaults with the caller's values on top; unknown keys are refused."""
    defaults = BACKENDS[backend][2]
    unknown = set(given) - set(defaults)
    if unknown:
        raise ValueError(f"{backend} takes {sorted(defaults)}, not {sorted(unknown)}")
    return defaults | given


def snapshot(repo: str) -> Path | None:
    """The newest downloaded snapshot of a Hugging Face repo in the cache the model envs use
    (HF_HOME, else checkpoints/hf), or None."""
    hub = Path(os.environ.get("HF_HOME", ROOT / "checkpoints/hf")) / "hub"
    snaps = sorted(
        (hub / f"models--{repo.replace('/', '--')}" / "snapshots").glob("*"),
        key=lambda p: p.stat().st_mtime,
    )
    return snaps[-1] if snaps else None


def weights_cached(repo: str) -> bool:
    """Whether a Hugging Face repo is downloaded far enough to load: its newest snapshot has
    weights, every component model_index.json names and every shard its weight indexes list.
    Read from the cache without importing diffusers."""
    snap = snapshot(repo)
    if snap is None or not any(
        p.exists() for p in snap.rglob("*") if p.suffix in (".safetensors", ".bin")
    ):
        return False
    index = snap / "model_index.json"
    if index.exists():
        parts = json.loads(index.read_text())
        if any(
            isinstance(v, list) and not (snap / k).is_dir() for k, v in parts.items()
        ):
            return False
    elif not (snap / "config.json").exists():
        return False
    for idx in snap.rglob("*.index.json"):
        shards = set(json.loads(idx.read_text()).get("weight_map", {}).values())
        if not all(
            (idx.parent / s).exists() for s in shards
        ):  # exists() follows the symlink
            return False
    return True


def available(backend: str) -> bool:
    return all(weights_cached(repo) for repo in BACKENDS[backend][0])
