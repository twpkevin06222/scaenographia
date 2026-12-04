"""Photoreal view: a 3D Gaussian splat optimised from the keyframes, with gsplat.

No pretrained weights: the splat is fitted to this capture. Cameras are VGGT's poses
(recon/poses.json) and the starting Gaussians are VGGT's points (recon/points.ply), so the splat
lives in the recon frame. `bake` moves it into the viewer's frame through the registration
(capture.T_video_to_plan), which the register stage repeats whenever it reruns.

shortcut: colours are SH degree 0 (no view-dependent shine), so baking through a mirroring
transform stays exact; add higher SH bands with a matching rotation if glossy surfaces matter.
"""

import os
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image

SH_C0 = 0.28209479177387814  # degree-0 spherical harmonic: colour = SH_C0 * f_dc + 0.5
FIELDS = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
          "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]  # fmt: skip
# plan (x east, y south, z up) -> three.js world (x, y up, z = plan y)
PLAN_TO_VIEWER = np.array(
    [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=float
)


def _quat_to_mat(q: np.ndarray) -> np.ndarray:
    """(N, 4) wxyz quaternions -> (N, 3, 3) rotation matrices."""
    w, x, y, z = (q / np.linalg.norm(q, axis=1, keepdims=True)).T
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], 1)  # fmt: skip


def _mat_to_quat(r: np.ndarray) -> np.ndarray:
    """(N, 3, 3) rotation matrices -> (N, 4) wxyz quaternions (Shepperd's method, per largest term)."""
    t = np.stack(
        [r[:, 0, 0] + r[:, 1, 1] + r[:, 2, 2], r[:, 0, 0], r[:, 1, 1], r[:, 2, 2]], 1
    )
    k = t.argmax(1)
    q = np.empty((len(r), 4))
    for i, (a, b, c) in enumerate(
        [(None, None, None), (0, 1, 2), (1, 2, 0), (2, 0, 1)]
    ):
        m = k == i
        if not m.any():
            continue
        rm = r[m]
        if i == 0:
            s = np.sqrt(1 + t[m, 0]) * 2
            q[m] = np.stack([s / 4, (rm[:, 2, 1] - rm[:, 1, 2]) / s, (rm[:, 0, 2] - rm[:, 2, 0]) / s,
                             (rm[:, 1, 0] - rm[:, 0, 1]) / s], 1)  # fmt: skip
        else:
            s = np.sqrt(1 + rm[:, a, a] - rm[:, b, b] - rm[:, c, c]) * 2
            v = np.empty((m.sum(), 4))
            v[:, 0] = (rm[:, c, b] - rm[:, b, c]) / s
            v[:, 1 + a] = s / 4
            v[:, 1 + b] = (rm[:, a, b] + rm[:, b, a]) / s
            v[:, 1 + c] = (rm[:, a, c] + rm[:, c, a]) / s
            q[m] = v
    return q


def read_splat(path: Path) -> dict[str, np.ndarray]:
    """A splat PLY written by write_splat (binary float32, FIELDS)."""
    data = path.read_bytes()
    end = data.index(b"end_header\n") + len(b"end_header\n")
    names = [
        ln.split()[-1]
        for ln in data[:end].decode().splitlines()
        if ln.startswith("property")
    ]
    v = np.frombuffer(data[end:], dtype=[(n, "<f4") for n in names])
    return {n: v[n].astype(np.float64) for n in names}


def write_splat(path: Path, s: dict[str, np.ndarray]) -> None:
    """The standard 3DGS PLY layout (what web splat viewers read), SH degree 0."""
    n = len(s["x"])
    v = np.empty(n, dtype=[(f, "<f4") for f in FIELDS])
    for f in FIELDS:
        v[f] = s[f]
    header = f"ply\nformat binary_little_endian 1.0\nelement vertex {n}\n"
    header += "".join(f"property float {f}\n" for f in FIELDS) + "end_header\n"
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(header.encode() + v.tobytes())
    tmp.replace(path)


def bake(s: dict[str, np.ndarray], m: np.ndarray) -> dict[str, np.ndarray]:
    """Apply a 4x4 similarity m (uniform scale, may mirror) to every Gaussian."""
    a = m[:3, :3]
    scale = float(np.cbrt(abs(np.linalg.det(a))))
    q = a / scale  # orthogonal, det +-1
    xyz = np.stack([s["x"], s["y"], s["z"]], 1) @ a.T + m[:3, 3]
    rot = q @ _quat_to_mat(np.stack([s[f"rot_{i}"] for i in range(4)], 1))
    if (
        np.linalg.det(q) < 0
    ):  # a Gaussian is symmetric: flipping one axis keeps it, and makes rot proper
        rot[:, :, 2] *= -1
    out = dict(s)
    out["x"], out["y"], out["z"] = xyz.T
    for i in range(3):
        out[f"scale_{i}"] = s[f"scale_{i}"] + np.log(scale)  # scales are stored as logs
    out.update({f"rot_{i}": c for i, c in enumerate(_mat_to_quat(rot).T)})
    return out


def viewer_matrix(t_video_to_plan) -> np.ndarray:
    """recon frame -> three.js world, as the viewer draws the point cloud."""
    return PLAN_TO_VIEWER @ np.asarray(t_video_to_plan, dtype=float)


def _ssim(a, b):
    """Mean SSIM of (1, 3, H, W) images in [0, 1], 11x11 Gaussian window."""
    import torch
    import torch.nn.functional as F

    g = torch.exp(-((torch.arange(11, device=a.device) - 5.0) ** 2) / (2 * 1.5**2))
    w = (g[:, None] * g[None, :] / g.sum() ** 2).expand(3, 1, 11, 11)
    blur = lambda x: F.conv2d(x, w, padding=5, groups=3)
    mu_a, mu_b = blur(a), blur(b)
    va, vb, cov = (
        blur(a * a) - mu_a**2,
        blur(b * b) - mu_b**2,
        blur(a * b) - mu_a * mu_b,
    )
    c1, c2 = 0.01**2, 0.03**2
    return (
        ((2 * mu_a * mu_b + c1) * (2 * cov + c2))
        / ((mu_a**2 + mu_b**2 + c1) * (va + vb + c2))
    ).mean()


DEPTH_CELL = (
    8  # px: depth targets are per cell, so gaps in the cloud do not show what is behind
)


def depth_targets(
    viewmats: np.ndarray, ks: np.ndarray, sizes: list[tuple[int, int]], xyz: np.ndarray
) -> list[np.ndarray]:
    """Per camera, the depth of the nearest cloud point in each DEPTH_CELL x DEPTH_CELL cell of an
    (h, w) image; 0 where no point lands."""
    out = []
    for vm, k, (h, w) in zip(viewmats, ks, sizes, strict=True):
        cam = xyz @ vm[:3, :3].T + vm[:3, 3]
        z = cam[:, 2]
        front = z > 1e-6
        uv = cam[front, :2] / z[front, None] * [k[0, 0], k[1, 1]] + [k[0, 2], k[1, 2]]
        gh, gw = h // DEPTH_CELL, w // DEPTH_CELL
        cx, cy = (
            (uv[:, 0] // DEPTH_CELL).astype(int),
            (uv[:, 1] // DEPTH_CELL).astype(int),
        )
        ok = (cx >= 0) & (cx < gw) & (cy >= 0) & (cy < gh)
        d = np.full(gh * gw, np.inf)
        np.minimum.at(d, cy[ok] * gw + cx[ok], z[front][ok])
        out.append(np.where(np.isfinite(d), d, 0).reshape(gh, gw))
    return out


def train(
    images: list[np.ndarray], viewmats: np.ndarray, ks: np.ndarray, xyz: np.ndarray, rgb: np.ndarray,
    iterations: int = 7000, progress: Callable[[float, str], None] = lambda p, m: None, seed: int = 0,
    depths: list[np.ndarray] | None = None, depth_weight: float = 0.1,
) -> dict[str, np.ndarray]:  # fmt: skip
    """Fit Gaussians to `images` (H x W x 3 uint8) seen by cameras viewmats (N, 4, 4, world ->
    camera, OpenCV) with intrinsics ks (N, 3, 3), starting from points xyz/rgb. Returns the splat
    in the same frame as the cameras, as write_splat fields.

    depths (from depth_targets) also pull each cell's rendered depth towards the cloud's, by
    relative error with depth_weight: geometry the colours alone leave loose (blank walls, views
    from off the filmed path) stays on the reconstructed surfaces."""
    os.environ.setdefault(
        "TORCH_CUDA_ARCH_LIST", "12.0"
    )  # gsplat compiles its kernels on first use
    import torch
    from gsplat import rasterization
    from gsplat.strategy import DefaultStrategy
    from scipy.spatial import cKDTree

    torch.manual_seed(seed)
    dev = "cuda"
    dt = (
        [torch.tensor(d, dtype=torch.float32, device="cuda") for d in depths]
        if depths
        else None
    )
    gt = [
        torch.from_numpy(im).to(dev) for im in images
    ]  # uint8 on the GPU: ~170 MB for 60 HD frames
    vm = torch.tensor(viewmats, dtype=torch.float32, device=dev)
    kk = torch.tensor(ks, dtype=torch.float32, device=dev)
    centres = np.linalg.inv(viewmats)[:, :3, 3]
    scene_scale = (
        float(np.linalg.norm(centres - centres.mean(0), axis=1).max() * 1.1) or 1.0
    )

    d, _ = cKDTree(xyz).query(xyz, k=4)
    n = len(xyz)
    params = torch.nn.ParameterDict({
        "means": torch.tensor(xyz, dtype=torch.float32),
        "scales": torch.log(torch.tensor(np.maximum(d[:, 1:].mean(1), 1e-7), dtype=torch.float32))[:, None].repeat(1, 3),
        "quats": torch.nn.functional.normalize(torch.randn(n, 4), dim=-1),
        "opacities": torch.logit(torch.full((n,), 0.1)),
        "sh0": ((torch.tensor(rgb, dtype=torch.float32) / 255 - 0.5) / SH_C0)[:, None, :],
    }).to(dev)  # fmt: skip
    lrs = {
        "means": 1.6e-4 * scene_scale,
        "scales": 5e-3,
        "quats": 1e-3,
        "opacities": 5e-2,
        "sh0": 2.5e-3,
    }
    optimizers = {
        k: torch.optim.Adam([params[k]], lr=lr, eps=1e-15) for k, lr in lrs.items()
    }
    means_decay = torch.optim.lr_scheduler.ExponentialLR(
        optimizers["means"], 0.01 ** (1 / iterations)
    )
    strategy = DefaultStrategy(verbose=False)
    strategy.check_sanity(params, optimizers)
    state = strategy.initialize_state(scene_scale=scene_scale)

    rng = np.random.default_rng(seed)
    order: list[int] = []
    for step in range(iterations):
        if not order:
            order = rng.permutation(len(gt)).tolist()
        i = order.pop()
        h, w = gt[i].shape[:2]
        render, _, info = rasterization(
            params["means"], params["quats"], torch.exp(params["scales"]), torch.sigmoid(params["opacities"]),
            params["sh0"], vm[i : i + 1], kk[i : i + 1], w, h, sh_degree=0,
            packed=False,  # the densification strategy reads per-camera radii
            render_mode="RGB+ED" if dt else "RGB",
        )  # fmt: skip
        strategy.step_pre_backward(params, optimizers, state, step, info)
        pred = render[0, ..., :3].clamp(0, 1).permute(2, 0, 1)[None]
        target = gt[i].permute(2, 0, 1)[None].float() / 255
        loss = 0.8 * (pred - target).abs().mean() + 0.2 * (1 - _ssim(pred, target))
        if dt:
            cells = torch.nn.functional.avg_pool2d(render[..., 3][None], DEPTH_CELL)[
                0, 0
            ]
            d = dt[i][: cells.shape[0], : cells.shape[1]]
            known = d > 0
            loss = (
                loss
                + depth_weight * ((cells[known] - d[known]).abs() / d[known]).mean()
            )
        loss.backward()
        strategy.step_post_backward(params, optimizers, state, step, info, packed=False)
        for opt in optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)
        means_decay.step()
        if step % 100 == 0:
            progress(
                step / iterations,
                f"step {step}, {len(params['means'])} gaussians, loss {loss.item():.3f}",
            )

    p = {k: v.detach().cpu().numpy().astype(np.float64) for k, v in params.items()}
    out = {f: c for f, c in zip(("x", "y", "z"), p["means"].T, strict=True)}
    out |= {f"f_dc_{i}": p["sh0"][:, 0, i] for i in range(3)}
    out["opacity"] = p["opacities"]
    out |= {f"scale_{i}": p["scales"][:, i] for i in range(3)}
    out |= {f"rot_{i}": p["quats"][:, i] for i in range(4)}
    return out


def load_views(
    root: Path, max_side: int = 1280
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    """Keyframes downscaled to max_side, with world->camera 4x4s and intrinsics to match."""
    import json

    poses = json.loads((root / "recon" / "poses.json").read_text())
    cams = {c["camera_id"]: c for c in poses["cameras"]}
    images, viewmats, ks = [], [], []
    for im in poses["images"]:
        cam = cams[im["camera_id"]]
        f = min(1.0, max_side / max(cam["width"], cam["height"]))
        w, h = round(cam["width"] * f), round(cam["height"] * f)
        images.append(
            np.asarray(
                Image.open(root / "frames" / im["name"])
                .convert("RGB")
                .resize((w, h), Image.LANCZOS)
            )
        )
        fx, fy, cx, cy = cam["params"]
        ks.append(
            [
                [fx * w / cam["width"], 0, cx * w / cam["width"]],
                [0, fy * h / cam["height"], cy * h / cam["height"]],
                [0, 0, 1],
            ]
        )
        v = np.eye(4)
        v[:3, :3], v[:3, 3] = _quat_to_mat(np.array([im["qvec"]]))[0], im["tvec"]
        viewmats.append(v)
    return images, np.array(viewmats), np.array(ks)
