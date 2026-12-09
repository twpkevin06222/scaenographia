"""Keyframes -> camera poses + point cloud with MASt3R-SLAM (third_party/MASt3R-SLAM), for long
walkthroughs that do not fit one VGGT pass.

Upstream's main.py runs tracking, a back-end process and a GUI process. Here the same steps run in
one process, in order, as upstream's single_thread mode does: track each frame against the last
keyframe; on a new keyframe, add factors to the previous keyframe and to retrieved ones (loop
closure) and solve; when tracking is lost, relocalize against retrieved keyframes. The camera is
uncalibrated (phone video), so poses come from ray-based optimisation and each keyframe's
intrinsics are fitted to its MASt3R pointmap.

Outputs match vggt_recon: world-to-camera extrinsics (COLMAP/OpenCV), pinhole intrinsics at the
original image resolution, and a coloured point cloud, all in the first keyframe's frame and at
MASt3R's (roughly metric, not trusted) scale; the register stage fixes scale against the plan.
"""

import argparse
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SLAM = ROOT / "third_party" / "MASt3R-SLAM"
CONFIG = SLAM / "config" / "base.yaml"
# Naver's MASt3R checkpoints: CC BY-NC-SA 4.0 (non-commercial), see third_party/LICENSES.md.
STEM = "MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric"
IMG_SIZE = 512  # MASt3R's long side
# longest time between consecutive frames SLAM can track across (a 10 fps stream has 0.1 s)
MAX_GAP_S = 0.5
CONF_THRESHOLD = (
    1.5  # average confidence a point needs to go in the cloud (upstream viewer default)
)


def checkpoint_dir() -> Path:
    return Path(os.environ.get("MAST3R_CHECKPOINTS", ROOT / "checkpoints" / "mast3r"))


def checkpoints() -> dict[str, Path]:
    """The matcher as Naver's Hugging Face snapshot (naver/<STEM>: config.json +
    model.safetensors, the same weights as their .pth); retrieval files from Naver's server."""
    d = checkpoint_dir()
    return {
        "model": d / STEM / "model.safetensors",
        "retrieval": d / f"{STEM}_retrieval_trainingfree.pth",
        "codebook": d / f"{STEM}_retrieval_codebook.pkl",
    }


def load_model() -> Any:
    from mast3r_slam.mast3r_utils import load_mast3r

    missing = [str(p) for p in checkpoints().values() if not p.is_file()]
    if missing:  # weights are downloaded explicitly, never during a job
        raise FileNotFoundError(
            "MASt3R checkpoints missing: "
            + ", ".join(missing)
            + " (see third_party/LICENSES.md)"
        )
    return load_mast3r(str(checkpoints()["model"].parent), device="cuda")


class _LocalManager:
    """What SharedKeyframes needs from a multiprocessing.Manager, for one process."""

    class _Value:
        def __init__(self, value: Any) -> None:
            self.value = value

    def RLock(self) -> Any:
        return threading.RLock()

    def Value(self, _typecode: str, value: Any) -> "_LocalManager._Value":
        return self._Value(value)


def fit_focal(points: np.ndarray, conf: np.ndarray, h: int, w: int) -> float:
    """Focal length (pixels) of a pinhole camera at the image centre that best reprojects a
    camera-frame pointmap (h*w, 3): least squares over confident points in front of the camera."""
    v, u = np.mgrid[0:h, 0:w]
    a, b = u.ravel() + 0.5 - w / 2, v.ravel() + 0.5 - h / 2
    x, y, z = points.T
    ok = (z > 1e-6) & (conf > np.median(conf))
    px, py = x[ok] / z[ok], y[ok] / z[ok]
    return float((a[ok] * px + b[ok] * py).sum() / (px * px + py * py).sum())


def world_to_camera(t_wc: np.ndarray) -> np.ndarray:
    """lietorch SE3 data (tx, ty, tz, qx, qy, qz, qw), camera to world -> 3x4 world to camera."""
    t, (qx, qy, qz, qw) = t_wc[:3], t_wc[3:7]
    r = np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ])  # fmt: skip
    return np.concatenate([r.T, (-r.T @ t)[:, None]], axis=1)


def _read(path: Path) -> np.ndarray:
    import cv2

    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def run(
    paths: list[Path],
    model: Any,
    progress: Callable[[float, str], None] = lambda p, m: None,
) -> dict[str, Any]:
    """Track `paths` in order. Returns keyframe indices into `paths`, extrinsics (n, 3, 4),
    intrinsics at the original resolution (n, 3, 3), points (m, 3), colours (m, 3) uint8, and
    stats: keyframes, relocalisations, lost frames (tracking failed, no relocalisation)."""
    import lietorch
    import torch
    from mast3r_slam.config import config, load_config
    from mast3r_slam.frame import Mode, SharedKeyframes, create_frame
    from mast3r_slam.global_opt import FactorGraph
    from mast3r_slam.lietorch_utils import as_SE3
    from mast3r_slam.mast3r_utils import (
        load_retriever,
        mast3r_inference_mono,
        resize_img,
    )
    from mast3r_slam.tracker import FrameTracker

    load_config(str(CONFIG))
    config["single_thread"], config["use_calib"] = True, False
    device = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True

    first = _read(paths[0])
    h, w = resize_img(first, IMG_SIZE)["true_shape"][0]
    keyframes = SharedKeyframes(_LocalManager(), int(h), int(w), device=device)
    graph = FactorGraph(model, keyframes, None, device)
    # the retrieval checkpoint stores its training args; allow just that class, keep weights_only
    with torch.serialization.safe_globals([argparse.Namespace]):
        retrieval = load_retriever(
            model, str(checkpoints()["retrieval"]), device=device
        )
    tracker = FrameTracker(model, keyframes, device)
    k, thresh = config["retrieval"]["k"], config["retrieval"]["min_thresh"]

    def optimise(idx: int) -> None:
        """Upstream's back-end step for a new keyframe."""
        found = retrieval.update(
            keyframes[idx], add_after_query=True, k=k, min_thresh=thresh
        )
        others = ({idx - 1} if idx > 0 else set()) | set(found)
        others.discard(idx)
        if others:
            graph.add_factors(
                list(others), [idx] * len(others), config["local_opt"]["min_match_frac"]
            )
        graph.solve_GN_rays()

    def relocalise(frame: Any) -> bool:
        """Upstream's relocalization: try the frame as a keyframe against retrieved ones."""
        found = retrieval.update(frame, add_after_query=False, k=k, min_thresh=thresh)
        if not found:
            fails["no_candidates"] += 1
            return False
        keyframes.append(frame)
        n = len(keyframes)
        if not graph.add_factors([n - 1] * len(found), list(found), config["reloc"]["min_match_frac"],
                                 is_reloc=config["reloc"]["strict"]):  # fmt: skip
            keyframes.pop_last()
            fails["rejected"] += 1
            return False
        retrieval.update(frame, add_after_query=True, k=k, min_thresh=thresh)
        keyframes.T_WC[n - 1] = keyframes.T_WC[found[0]].clone()
        graph.solve_GN_rays()
        return True

    mode, last = Mode.INIT, None
    relocs = lost = 0
    fails = {
        "no_candidates": 0,
        "rejected": 0,
    }  # why relocalisation failed, per lost frame
    with torch.no_grad():
        for i, path in enumerate(paths):
            progress(
                i / len(paths),
                f"MASt3R-SLAM frame {i + 1}/{len(paths)}, {len(keyframes)} keyframes",
            )
            t_wc = (
                lietorch.Sim3.Identity(1, device=device) if last is None else last.T_WC
            )
            frame = create_frame(
                i,
                first if i == 0 else _read(path),
                t_wc,
                img_size=IMG_SIZE,
                device=device,
            )
            add = False
            if mode is Mode.INIT:
                x, c = mast3r_inference_mono(model, frame)
                frame.update_pointmap(x, c)
                keyframes.append(frame)
                optimise(len(keyframes) - 1)
                mode = Mode.TRACKING
            elif mode is Mode.TRACKING:
                add, _, lost_track = tracker.track(frame)
                if lost_track:
                    mode = Mode.RELOC
            else:
                x, c = mast3r_inference_mono(model, frame)
                frame.update_pointmap(x, c)
                if relocalise(frame):
                    mode, relocs = Mode.TRACKING, relocs + 1
                else:
                    lost += 1
            last = frame
            if add:
                keyframes.append(frame)
                optimise(len(keyframes) - 1)

    progress(0.95, "keyframe poses and points")
    ids, extrinsics, intrinsics, points, colours = [], [], [], [], []
    for j in range(len(keyframes)):
        kf = keyframes[j]
        idx = int(kf.frame_id)
        raw = _read(paths[idx]) if idx else first
        _, (sw, sh, cw, ch) = resize_img(raw, IMG_SIZE, return_transformation=True)
        kh, kw = (int(v) for v in kf.img_shape.flatten()[:2])
        conf = kf.get_average_conf().cpu().numpy().reshape(-1)
        f = fit_focal(kf.X_canon.cpu().numpy().reshape(-1, 3), conf, kh, kw)
        intrinsics.append(
            np.array(
                [
                    [f * sw, 0, (kw / 2 + cw) * sw],
                    [0, f * sh, (kh / 2 + ch) * sh],
                    [0, 0, 1],
                ]
            )
        )
        extrinsics.append(world_to_camera(as_SE3(kf.T_WC).data.numpy().reshape(-1)))
        keep = conf > CONF_THRESHOLD
        points.append(kf.T_WC.act(kf.X_canon).cpu().numpy().reshape(-1, 3)[keep])
        colours.append(
            (kf.uimg.cpu().numpy().reshape(-1, 3)[keep] * 255).astype(np.uint8)
        )
        ids.append(idx)
    return {
        "keyframes": ids,
        "extrinsics": np.stack(extrinsics),
        "intrinsics": np.stack(intrinsics),
        "points": np.concatenate(points),
        "colors": np.concatenate(colours),
        "stats": {
            "keyframes": len(ids),
            "relocalisations": relocs,
            "lost_frames": lost,
            "reloc_no_candidates": fails["no_candidates"],
            "reloc_rejected": fails["rejected"],
        },
    }


def timed(
    fn: Callable[[], dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, float | None]]:
    """Run fn and measure it: wall time and peak reserved VRAM (the number that decides fit)."""
    import torch

    gpu = torch.cuda.is_available()
    if gpu:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    out = fn()
    if gpu:
        torch.cuda.synchronize()
    peak = round(torch.cuda.max_memory_reserved() / 2**30, 2) if gpu else None
    return out, {
        "seconds": round(time.perf_counter() - start, 1),
        "peak_vram_gib": peak,
    }
