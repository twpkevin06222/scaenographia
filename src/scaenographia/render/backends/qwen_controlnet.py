"""Qwen-Image + InstantX ControlNet-Union (both Apache-2.0): text to image held to the view by
depth and canny edges, one union net applied twice. Transformer in FP8 storage, offloaded."""

from typing import Any

from diffusers import (
    QwenImageControlNetModel,
    QwenImageControlNetPipeline,
    QwenImageMultiControlNetModel,
)
from PIL import Image

from scaenographia.render.backends import BACKENDS, Job
from scaenographia.render.backends._common import (
    DTYPE,
    fp8_transformer,
    generator,
    step_progress,
)

MODELS = BACKENDS["qwen_controlnet"][0]


def load() -> Any:
    union = QwenImageControlNetModel.from_pretrained(MODELS[1], torch_dtype=DTYPE)
    pipe = QwenImageControlNetPipeline.from_pretrained(
        MODELS[0],
        transformer=fp8_transformer(MODELS[0]),
        controlnet=QwenImageMultiControlNetModel([union]),
        torch_dtype=DTYPE,
    )
    pipe.enable_model_cpu_offload()
    return pipe


def run(pipe: Any, job: Job) -> Image.Image:
    s = job["strengths"]
    return pipe(
        prompt=job["prompt"],
        negative_prompt=job["negative_prompt"],
        control_image=[
            Image.open(job["depth"]).convert("RGB"),
            Image.open(job["edges"]).convert("RGB"),
        ],
        controlnet_conditioning_scale=[float(s["depth"]), float(s["canny"])],
        control_guidance_end=float(s["control_end"]),
        true_cfg_scale=float(s["true_cfg_scale"]),
        num_inference_steps=int(s["steps"]),
        callback_on_step_end=step_progress(int(s["steps"])),
        width=job["width"],
        height=job["height"],
        generator=generator(job["seed"]),
    ).images[0]
