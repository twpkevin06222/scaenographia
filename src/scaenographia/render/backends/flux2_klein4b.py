"""FLUX.2 [klein] 4B (Apache-2.0; never the 9B or [dev], both non-commercial): fast 4-step
previews from the beauty pass as reference image, plus an optional style reference. Small
enough for bf16; components offloaded in turn to leave room."""

from typing import Any

from diffusers import Flux2KleinPipeline
from PIL import Image

from scaenographia.render.backends import BACKENDS, Job
from scaenographia.render.backends._common import DTYPE, generator, step_progress

MODELS = BACKENDS["flux2_klein4b"][0]


def load() -> Any:
    pipe = Flux2KleinPipeline.from_pretrained(MODELS[0], torch_dtype=DTYPE)
    pipe.enable_model_cpu_offload()
    return pipe


def run(pipe: Any, job: Job) -> Image.Image:
    s = job["strengths"]
    images = [Image.open(job["beauty"]).convert("RGB")]
    if job["reference"]:
        images.append(Image.open(job["reference"]).convert("RGB"))
    return pipe(
        image=images,
        prompt=job["prompt"],
        guidance_scale=float(s["guidance_scale"]),
        num_inference_steps=int(s["steps"]),
        callback_on_step_end=step_progress(int(s["steps"])),
        width=job["width"],
        height=job["height"],
        generator=generator(job["seed"]),
    ).images[0]
