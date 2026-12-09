"""Keyframes -> camera poses + point cloud with VGGT (third_party/vggt).

VGGT predicts all frames of a chunk jointly. Videos longer than one chunk run as overlapping
chunks; each chunk is aligned to the previous one with a similarity transform (Umeyama) fitted on
the overlap frames' depth points, which share pixels and so need no matching.

Outputs follow COLMAP/OpenCV conventions (x right, y down, z forward; R, t map world to camera).
The world frame is the first keyframe's camera, and the scale is arbitrary: VGGT reconstructs
up to scale, and the register stage fixes metric scale against the floor plan.
"""

import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

# One pass for a typical floor walkthrough: chunk seams bend walls, which then fail registration.
# Peak reserved VRAM on the RTX 5090 (bf16 autocast, VGGT-1B, 518x518 portrait input, the worst
# case): 161 frames = 24.0 GiB, 200 frames = 28.6 GiB, 43.9 s. That fits only with the vLLM
# server asleep (reconstruct is a heavy stage). Measured with `scripts/bench_vggt.py`.
DEFAULT_CHUNK = 200
DEFAULT_OVERLAP = 8
# Non-commercial (CC-BY-NC-4.0). Set VGGT_CHECKPOINT=facebook/VGGT-1B-Commercial once your
# Hugging Face account has access; see third_party/LICENSES.md.
DEFAULT_CHECKPOINT = "facebook/VGGT-1B"
MODEL_WIDTH = 518  # VGGT's input width; heights are multiples of 14 (its patch size)


def checkpoint() -> str:
    return os.environ.get("VGGT_CHECKPOINT", DEFAULT_CHECKPOINT)


def load_model() -> Any:
    import torch
    from vggt.models.vggt import VGGT

    try:  # weights are downloaded explicitly, never during a job
        model = VGGT.from_pretrained(checkpoint(), local_files_only=True)
    except OSError as e:
        raise RuntimeError(
            f"VGGT weights {checkpoint()} are not downloaded: "
            f"uv run hf download {checkpoint()} model.safetensors config.json"
        ) from e
    return model.to("cuda" if torch.cuda.is_available() else "cpu").eval()


def model_hw(width: int, height: int) -> tuple[int, int]:
    """Model input size for an image, as VGGT's load_and_preprocess_images(mode="crop") makes it."""
    h = round(height * (MODEL_WIDTH / width) / 14) * 14
    return min(h, MODEL_WIDTH), MODEL_WIDTH


def to_image_intrinsics(k: np.ndarray, width: int, height: int) -> np.ndarray:
    """Intrinsics at model resolution -> intrinsics of the original frame (undoing resize + crop)."""
    resized_h = round(height * (MODEL_WIDTH / width) / 14) * 14
    crop_top = max(0, (resized_h - MODEL_WIDTH) // 2)
    sx, sy = width / MODEL_WIDTH, height / resized_h
    out = k.astype(np.float64).copy()
    out[0, 0], out[0, 2] = k[0, 0] * sx, k[0, 2] * sx
    out[1, 1], out[1, 2] = k[1, 1] * sy, (k[1, 2] + crop_top) * sy
    return out


def chunk_ranges(n: int, size: int, overlap: int) -> list[tuple[int, int]]:
    """[start, end) ranges covering n frames, consecutive ranges sharing `overlap` frames."""
    if size <= overlap:
        raise ValueError(f"chunk size {size} must exceed overlap {overlap}")
    starts = range(0, max(n - overlap, 1), size - overlap)
    return [(s, min(s + size, n)) for s in starts]


def umeyama(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Similarity (s, R, t) minimising |s R src + t - dst|^2 over (N, 3) point pairs."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    u, d, vt = np.linalg.svd(xd.T @ xs / len(src))
    sign = np.eye(3)
    sign[2, 2] = np.sign(np.linalg.det(u @ vt)) or 1.0
    r = u @ sign @ vt
    s = float(np.trace(np.diag(d) @ sign) / xs.var(0).sum())
    return s, r, mu_d - s * r @ mu_s


def apply_similarity(s, r, t, points, extrinsics):
    """Move a chunk into the global frame: points x -> s R x + t; camera-from-world [Rc | tc]
    -> [Rc R^T | s tc - Rc R^T t] (camera axes kept, translation rescaled to the global scale)."""
    rc, tc = extrinsics[:, :, :3], extrinsics[:, :, 3]
    r_new = rc @ r.T
    t_new = s * tc - r_new @ t
    return points @ (s * r).T + t, np.concatenate([r_new, t_new[..., None]], axis=-1)


def run_chunk(model, paths: list[Path]) -> dict[str, np.ndarray]:
    """One joint VGGT pass (cameras + depth, as upstream demo_colmap.py does it)."""
    import torch
    from vggt.utils.geometry import unproject_depth_map_to_point_map
    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    device = next(model.parameters()).device
    images = load_and_preprocess_images([str(p) for p in paths]).to(device)[None]
    with torch.no_grad():
        with torch.autocast(device.type, dtype=torch.bfloat16):
            tokens, ps_idx = model.aggregator(images)
        pose_enc = model.camera_head(tokens)[-1]
        extrinsics, intrinsics = pose_encoding_to_extri_intri(
            pose_enc, images.shape[-2:]
        )
        depth, conf = model.depth_head(tokens, images, ps_idx)
    extrinsics = extrinsics[0].float().cpu().numpy()
    intrinsics = intrinsics[0].float().cpu().numpy()
    depth = depth[0].float().cpu().numpy()
    return {
        "extrinsics": extrinsics,
        "intrinsics": intrinsics,
        "points": unproject_depth_map_to_point_map(
            depth, extrinsics, intrinsics
        ),  # (S,H,W,3)
        "conf": conf[0].float().cpu().numpy(),  # (S,H,W)
        "colors": (images[0].permute(0, 2, 3, 1).float().cpu().numpy() * 255).astype(
            np.uint8
        ),
    }


def reconstruct(
    paths: list[Path],
    run: Callable[[list[Path]], dict[str, np.ndarray]],
    chunk_size: int = DEFAULT_CHUNK,
    overlap: int = DEFAULT_OVERLAP,
    progress: Callable[[float, str], None] = lambda p, m: None,
) -> dict[str, np.ndarray]:
    """Run `run` per chunk and stitch the chunks into the first chunk's frame."""
    ranges = chunk_ranges(len(paths), chunk_size, overlap)
    out: dict[str, list[np.ndarray]] = {}
    prev = None
    for i, (a, b) in enumerate(ranges):
        progress(
            i / len(ranges), f"VGGT chunk {i + 1}/{len(ranges)} (frames {a}-{b - 1})"
        )
        c = run(paths[a:b])
        if prev is not None:
            n = prev[1] - a  # frames shared with the previous chunk
            src, dst = c["points"][:n], out["points"][-1][-n:]
            ok = (c["conf"][:n] > np.median(c["conf"][:n])) & (
                out["conf"][-1][-n:] > np.median(out["conf"][-1][-n:])
            )
            s, r, t = umeyama(src[ok].astype(np.float64), dst[ok].astype(np.float64))
            c["points"], c["extrinsics"] = apply_similarity(
                s, r, t, c["points"], c["extrinsics"]
            )
            c = {
                k: v[n:] for k, v in c.items()
            }  # the earlier chunk keeps the shared frames
        for k, v in c.items():
            out.setdefault(k, []).append(v)
        prev = (a, b)
    progress(1.0, "VGGT done")
    return {k: np.concatenate(v) for k, v in out.items()}


def quat_wxyz(rotations: np.ndarray) -> np.ndarray:
    import torch
    from vggt.utils.rotation import mat_to_quat  # returns x, y, z, w

    q = mat_to_quat(torch.from_numpy(rotations).double()).numpy()
    return np.concatenate([q[:, 3:], q[:, :3]], axis=1)


def write_poses(path: Path, names, sizes, extrinsics, intrinsics, meta: dict) -> None:
    """COLMAP-style JSON: one PINHOLE camera per image, `intrinsics` (n, 3, 3) at each image's
    own resolution (both reconstructors estimate them per frame)."""
    qs = quat_wxyz(extrinsics[:, :, :3])
    cameras, images = [], []
    for i, (name, (w, h)) in enumerate(zip(names, sizes, strict=True)):
        k = intrinsics[i]
        cameras.append({
            "camera_id": i + 1, "model": "PINHOLE", "width": w, "height": h,
            "params": [k[0, 0], k[1, 1], k[0, 2], k[1, 2]],
        })  # fmt: skip
        images.append({
            "image_id": i + 1, "camera_id": i + 1, "name": name,
            "qvec": qs[i].tolist(), "tvec": extrinsics[i, :, 3].tolist(),
        })  # fmt: skip
    path.write_text(
        json.dumps(
            {
                "convention": "COLMAP/OpenCV: x right, y down, z forward; qvec (w, x, y, z) and "
                "tvec map world to camera",
                "world": "camera of the first keyframe",
                "units": "arbitrary (reconstructed up to scale); the register stage fixes it",
                **meta,
                "cameras": cameras,
                "images": images,
            },
            indent=2,
        )
    )


def write_ply(path: Path, xyz: np.ndarray, rgb: np.ndarray) -> None:
    """Binary little-endian PLY with float xyz and uchar rgb."""
    v = np.empty(
        len(xyz),
        dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")],
    )  # fmt: skip
    v["x"], v["y"], v["z"] = xyz.T
    v["red"], v["green"], v["blue"] = rgb.T
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(v)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    )
    with path.open("wb") as f:
        f.write(header.encode())
        v.tofile(f)


def select_points(result, conf_percentile: float, max_points: int, seed: int = 0):
    """Confident points only, then a fixed-seed random subsample if there are too many."""
    conf = result["conf"]
    keep = (conf > np.percentile(conf, conf_percentile)) & (conf > 1e-5)
    xyz, rgb = result["points"][keep], result["colors"][keep]
    if len(xyz) > max_points:
        idx = np.random.default_rng(seed).choice(len(xyz), max_points, replace=False)
        xyz, rgb = xyz[idx], rgb[idx]
    return xyz, rgb
