"""Cut an object out of a reference image with SAM 2.1 (facebook/sam2.1-hiera-large, Apache 2.0),
prompted by a click or a box in image pixels."""

import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from scaenographia.objects.catalog import ROOT

CONFIG = "configs/sam2.1/sam2.1_hiera_l.yaml"  # inside the sam2 package
PAD = 0.06  # cutout margin around the mask's box, as a share of its larger side


def checkpoint() -> Path:
    return Path(
        os.environ.get(
            "SAM2_CHECKPOINT", ROOT / "checkpoints/sam2/sam2.1_hiera_large.pt"
        )
    )


def load_model() -> Any:
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    path = checkpoint()
    if not path.exists():
        raise RuntimeError(
            f"SAM 2.1 weights not found at {path} (facebook/sam2.1-hiera-large)"
        )
    return SAM2ImagePredictor(build_sam2(CONFIG, str(path), device="cuda"))


def segment(
    predictor: Any, rgb: np.ndarray, point: tuple[float, float] | None = None,
    box: tuple[float, float, float, float] | None = None,
) -> tuple[np.ndarray, float]:  # fmt: skip
    """The best mask (bool, H x W) for a click and/or a box, and the model's score for it."""
    import torch

    if point is None and box is None:
        raise ValueError("click the object or draw a box around it")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        predictor.set_image(rgb)
        masks, scores, _ = predictor.predict(
            point_coords=None if point is None else np.array([point], float),
            point_labels=None if point is None else np.array([1]),
            box=None if box is None else np.array(box, float),
            # a lone click is ambiguous (seat, chair, chairs): take the best of three
            multimask_output=box is None,
        )
    best = int(np.argmax(scores))
    return masks[best].astype(bool), float(scores[best])


def cutout(rgb: np.ndarray, mask: np.ndarray) -> Image.Image:
    """The object on a transparent background, cropped to its mask with a margin."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        raise ValueError("the mask is empty; click on the object itself")
    pad = round(PAD * max(xs.ptp(), ys.ptp()))
    x0, y0 = max(xs.min() - pad, 0), max(ys.min() - pad, 0)
    x1, y1 = (
        min(xs.max() + pad + 1, mask.shape[1]),
        min(ys.max() + pad + 1, mask.shape[0]),
    )
    rgba = np.dstack([rgb, np.where(mask, 255, 0).astype(np.uint8)])
    return Image.fromarray(rgba[y0:y1, x0:x1], "RGBA")
