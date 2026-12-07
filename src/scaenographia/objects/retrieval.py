"""Find a reference object in the catalogue: SigLIP 2 image embeddings (open_clip's copy of
google/siglip2-base-patch16-256, Apache 2.0) of the cutout against catalogue thumbnails.

A match is used only above THRESHOLD; below it the object is generated instead. Thumbnails are
flat-shaded renders and cutouts are photos, so scores run lower than photo-to-photo ones."""

import hashlib
import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from scaenographia.objects.catalog import ASSETS, ROOT, CatalogItem, category_of

# Calibrated on the 47 Poly Haven models: each one's photoreal preview against our thumbnails.
# The same item scores 0.67-0.94 (median 0.85); a different item of its category scores up to
# 0.84, so a lead over the runner-up is required too. Together: 87% of catalogue items found,
# 9% of uncatalogued ones wrongly matched (the editor shows the match; Generate overrides it).
THRESHOLD = 0.80  # cosine similarity
MARGIN = 0.03
MODEL_DIR = ROOT / "checkpoints/siglip2"
INDEX = MODEL_DIR / "index.npz"


def load_model() -> Any:
    import open_clip

    model_dir = Path(os.environ.get("SIGLIP2_DIR", MODEL_DIR))
    if not (model_dir / "open_clip_model.safetensors").exists():
        raise RuntimeError(
            f"SigLIP 2 weights not found in {model_dir} (timm/ViT-B-16-SigLIP2-256)"
        )
    model, preprocess = open_clip.create_model_from_pretrained(
        f"local-dir:{model_dir}", device="cuda"
    )
    return model.eval(), preprocess


def _flatten(img: Image.Image) -> Image.Image:
    """Cutouts and thumbnails are transparent; embed both on white so the backgrounds match."""
    if img.mode != "RGBA":
        return img.convert("RGB")
    white = Image.new("RGBA", img.size, "white")
    return Image.alpha_composite(white, img).convert("RGB")


def embed(pack: Any, images: list[Image.Image]) -> np.ndarray:
    import torch

    model, preprocess = pack
    batch = torch.stack([preprocess(_flatten(i)) for i in images]).to("cuda")
    with torch.inference_mode():
        v = model.encode_image(batch).float()
    v = v / v.norm(dim=-1, keepdim=True)
    return v.cpu().numpy()


def _key(item_id: str, item: CatalogItem) -> str:
    path = ASSETS.parent / (item.thumbnail or "")
    stamp = path.stat().st_mtime_ns if path.is_file() else 0
    return hashlib.sha1(f"{item_id}:{item.thumbnail}:{stamp}".encode()).hexdigest()


def index(
    pack: Any, catalog: dict[str, CatalogItem], path: Path = INDEX
) -> dict[str, np.ndarray]:
    """Embeddings of every catalogue thumbnail, cached on disk and refreshed when one changes."""
    cached: dict[str, np.ndarray] = {}
    if path.exists():
        with np.load(path) as f:
            cached = {k: f[k] for k in f.files}
    out, todo = {}, []
    for item_id, item in catalog.items():
        if not item.thumbnail or not (ASSETS.parent / item.thumbnail).is_file():
            continue
        k = _key(item_id, item)
        if k in cached:
            out[item_id] = cached[k]
        else:
            todo.append((item_id, k))
    for i in range(0, len(todo), 32):
        chunk = todo[i : i + 32]
        imgs = [
            Image.open(ASSETS.parent / (catalog[iid].thumbnail or ""))
            for iid, _ in chunk
        ]
        for (iid, k), v in zip(chunk, embed(pack, imgs), strict=True):
            out[iid], cached[k] = v, v
    if todo:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **cached)
    return out


def rank(
    query: np.ndarray, vectors: dict[str, np.ndarray], catalog: dict[str, CatalogItem],
    category: str | None,
) -> list[tuple[str, float]]:  # fmt: skip
    """Catalogue entries by similarity to the query, best first; only the given category's
    entries when it has any."""
    ids = [
        i for i in vectors if category and category_of(i, catalog[i]) == category
    ] or list(vectors)
    scored = [(i, float(query @ vectors[i])) for i in ids]
    return sorted(scored, key=lambda x: -x[1])


def best_match(
    ranked: list[tuple[str, float]],
    threshold: float = THRESHOLD,
    margin: float = MARGIN,
) -> tuple[str, float] | None:
    """The top entry when it scores above the threshold and clearly beats the runner-up."""
    if not ranked or ranked[0][1] < threshold:
        return None
    if len(ranked) > 1 and ranked[0][1] - ranked[1][1] < margin:
        return None
    return ranked[0]
