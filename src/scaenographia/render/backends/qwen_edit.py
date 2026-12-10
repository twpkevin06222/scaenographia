"""Qwen-Image-Edit-2511 (Apache-2.0): multi-image edit, beauty + depth or edges + an optional
reference (at most 3). 20B transformer in FP8 storage, components offloaded to CPU in turn."""

from typing import Any

from diffusers import QwenImageEditPlusPipeline
from PIL import Image

from scaenographia.render.backends import BACKENDS, Job
from scaenographia.render.backends._common import (
    DTYPE,
    fp8_transformer,
    generator,
    step_progress,
)

MODELS = BACKENDS["qwen_edit"][0]


def load() -> Any:
    pipe = QwenImageEditPlusPipeline.from_pretrained(
        MODELS[0], transformer=fp8_transformer(MODELS[0]), torch_dtype=DTYPE
    )
    pipe.enable_model_cpu_offload()
    return pipe


def run(pipe: Any, job: Job) -> Image.Image:
    s = job["strengths"]
    images = [Image.open(job["beauty"]).convert("RGB"),
              Image.open(job["depth" if s["control"] == "depth" else "edges"]).convert("RGB")]  # fmt: skip
    if job["reference"]:
        images.append(Image.open(job["reference"]).convert("RGB"))
    return pipe(
        image=images,
        prompt=job["prompt"],
        negative_prompt=job["negative_prompt"],
        true_cfg_scale=float(s["true_cfg_scale"]),
        num_inference_steps=int(s["steps"]),
        callback_on_step_end=step_progress(int(s["steps"])),
        width=job["width"],
        height=job["height"],
        generator=generator(job["seed"]),
    ).images[0]
