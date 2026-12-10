"""TRELLIS.2 (microsoft/TRELLIS.2-4B, MIT): one RGBA cutout -> one textured GLB.

Run in this env by the main env's make_object stage (objects/generate.py):
    envs/trellis2/.venv/bin/python envs/trellis2/run.py --image cutout.png --out raw.glb --seed 0
Prints one JSON line with the time, peak VRAM and face count.

Inputs are SAM cutouts with an alpha channel, so TRELLIS.2 never runs its background remover;
its loader is stubbed so RMBG-2.0 (CC BY-NC, gated) is never downloaded either. The image
encoder is DINOv3 (gated; Meta DINOv3 License): accept its terms on Hugging Face first.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "third_party/TRELLIS.2"))
os.environ.setdefault("HF_HOME", str(ROOT / "checkpoints/hf"))
os.environ.setdefault("ATTN_BACKEND", "sdpa")  # dense attention: torch's own
os.environ.setdefault("SPARSE_ATTN_BACKEND", "xformers")  # sparse: flash_attn or xformers only
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")


class _NoBackgroundRemoval:
    """Stands in for BiRefNet/RMBG-2.0, which only runs on images without alpha."""

    def __init__(self, **_: object) -> None:
        pass

    def to(self, *_: object) -> "_NoBackgroundRemoval":
        return self

    cuda = cpu = to

    def __call__(self, image: object) -> object:
        raise RuntimeError("the input needs an alpha channel (a SAM cutout)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--faces", type=int, default=60_000, help="decimation target")
    ap.add_argument("--texture", type=int, default=2048)
    ap.add_argument("--pipeline", default="1024_cascade", help="512, 1024, 1024_cascade, 1536_cascade")
    args = ap.parse_args()

    import torch
    from PIL import Image

    from trellis2.pipelines import rembg

    rembg.BiRefNet = _NoBackgroundRemoval  # type: ignore[attr-defined]
    import o_voxel
    from trellis2.pipelines import Trellis2ImageTo3DPipeline

    image = Image.open(args.image)
    if image.mode != "RGBA":
        raise SystemExit("the input needs an alpha channel (a SAM cutout)")
    t0 = time.perf_counter()
    pipe = Trellis2ImageTo3DPipeline.from_pretrained("microsoft/TRELLIS.2-4B")
    pipe.cuda()
    loaded = time.perf_counter()
    mesh = pipe.run(image, seed=args.seed, pipeline_type=args.pipeline)[0]
    mesh.simplify(16_777_216)  # nvdiffrast's limit
    glb = o_voxel.postprocess.to_glb(
        vertices=mesh.vertices, faces=mesh.faces, attr_volume=mesh.attrs, coords=mesh.coords,
        attr_layout=mesh.layout, voxel_size=mesh.voxel_size, aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
        decimation_target=args.faces, texture_size=args.texture, verbose=False,
    )  # fmt: skip
    # no remesh: dual contouring at the 1024 grid gives ~50M faces and simplifying them OOMs 32 GB
    args.out.parent.mkdir(parents=True, exist_ok=True)
    glb.export(args.out)  # PNG textures (no EXT_texture_webp), so any glTF reader can open it
    done = time.perf_counter()
    print(
        json.dumps(
            {
                "load_s": round(loaded - t0, 1),
                "generate_s": round(done - loaded, 1),
                "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 2**20),
                "faces": int(len(glb.faces)) if hasattr(glb, "faces") else None,
                "seed": args.seed,
                "pipeline": args.pipeline,
            }
        )
    )


if __name__ == "__main__":
    main()
