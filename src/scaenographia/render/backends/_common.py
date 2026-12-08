"""Shared by the backends (envs/render only): FP8 weight storage and the seeded generator."""

from typing import Any

import torch
from diffusers import QwenImageTransformer2DModel

DTYPE = torch.bfloat16


def fp8_storage(model: Any) -> None:
    """Keep a 20B transformer's weights in FP8 (half of bf16), computing in bf16: storage only,
    so it needs no FP8 kernels (checked on sm_120 too)."""
    model.enable_layerwise_casting(
        storage_dtype=torch.float8_e4m3fn, compute_dtype=DTYPE
    )


def generator(seed: int) -> torch.Generator:
    return torch.Generator("cpu").manual_seed(seed)


def fp8_transformer(repo: str) -> Any:
    """Load a Qwen-Image transformer and cast it to FP8 before the rest of the pipeline loads:
    the bf16 transformer (41 GB) plus the text encoder outgrow RAM."""
    transformer = QwenImageTransformer2DModel.from_pretrained(
        repo, subfolder="transformer", torch_dtype=DTYPE
    )
    fp8_storage(transformer)
    return transformer
