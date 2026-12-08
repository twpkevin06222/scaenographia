"""Diffusion backends. Each module defines MODELS (Hugging Face repo ids), DEFAULTS (strengths and
steps), load() -> pipeline and run(pipeline, job) -> PIL image. They import torch and diffusers,
so only envs/render (envs/render/run.py) imports them; the main env uses the names and
defaults here, which import nothing heavy."""

from typing import TypedDict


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
