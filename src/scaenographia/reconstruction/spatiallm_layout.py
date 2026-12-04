"""Point cloud -> walls, doors, windows and object boxes with SpatialLM (third_party/SpatialLM).

SpatialLM expects a metric, gravity-aligned cloud: z up, metres, walls roughly along x/y. The VGGT
cloud is none of these (OpenCV axes, arbitrary scale), so `align` first finds a similarity transform
from the recon frame to a layout frame:
- up: mean camera up vector (handheld video is held roughly upright), refined by a plane fit to
  the floor (found under the camera path, see `floor_height`);
- yaw: the dominant wall direction (histogram of horizontal normals, folded mod 90 degrees);
- scale: the median camera height above the floor is taken as `camera_height` (default 1.5 m).
  Rough (~10%); the register stage fixes metric scale against the floor plan.
The layout frame has z up, the floor at z = 0 and its origin below the first camera.
"""

import json
from pathlib import Path
from typing import Any

import numpy as np

# Non-commercial (CC-BY-NC-4.0); see third_party/LICENSES.md.
CHECKPOINT = "manycore-research/SpatialLM1.1-Qwen-0.5B"
PROMPTS = {
    "all": "Detect walls, doors, windows, boxes.",
    "arch": "Detect walls, doors, windows.",
    "object": "Detect boxes.",
}


def _rotation_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Smallest rotation taking unit vector a onto unit vector b (Rodrigues)."""
    v, c = np.cross(a, b), float(a @ b)
    if np.linalg.norm(v) < 1e-12:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1 + c)


def _rot_z(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def floor_height(p: np.ndarray, centres: np.ndarray, bin_size: float) -> float:
    """Densest horizontal slab under the camera path and below camera height: the ground the
    camera was carried over. The lowest points of the cloud are often not floor (ground outside
    seen through glass, reflections in a shiny floor). With too few points there (e.g. cameras
    below the floor), the densest slab in the lowest quarter of the cloud."""
    from scipy.spatial import cKDTree

    d, _ = cKDTree(centres[:, :2]).query(p[:, :2])
    low = p[(d < 10 * bin_size) & (p[:, 2] < np.median(centres[:, 2])), 2]
    if len(low) < 100:
        lo, hi = np.percentile(p[:, 2], [0.5, 99.5])
        low = p[(p[:, 2] >= lo) & (p[:, 2] <= lo + 0.25 * (hi - lo)), 2]
    hist, edges = np.histogram(
        low, bins=max(int((low.max() - low.min()) / bin_size), 1)
    )
    i = int(hist.argmax())
    return float((edges[i] + edges[i + 1]) / 2)


def manhattan_yaw(normals: np.ndarray) -> float:
    """Angle of the dominant wall direction, folded into [0, 90) degrees, from near-horizontal normals."""
    n = normals[np.abs(normals[:, 2]) < 0.2]
    if len(n) < 100:
        return 0.0
    folded = np.mod(np.arctan2(n[:, 1], n[:, 0]), np.pi / 2)
    hist, edges = np.histogram(folded, bins=90, range=(0, np.pi / 2))
    hist = hist + np.roll(hist, 1) + np.roll(hist, -1)  # smooth, wrapping at 90 degrees
    i = int(hist.argmax())
    return float((edges[i] + edges[i + 1]) / 2)


def camera_centres_and_up(poses: dict) -> tuple[np.ndarray, np.ndarray]:
    """Camera centres and mean up vector (OpenCV: camera -y) in the recon frame."""
    import torch
    from vggt.utils.rotation import quat_to_mat  # x, y, z, w

    q = np.array([i["qvec"] for i in poses["images"]])  # w, x, y, z
    r = quat_to_mat(torch.from_numpy(np.concatenate([q[:, 1:], q[:, :1]], 1))).numpy()
    t = np.array([i["tvec"] for i in poses["images"]])
    centres = -np.einsum("nji,nj->ni", r, t)  # C = -R^T t
    up = -r[:, 1, :].mean(0)  # camera y axis in world is row 1 of R
    return centres, up / np.linalg.norm(up)


def align(
    xyz: np.ndarray,
    centres: np.ndarray,
    cam_up: np.ndarray,
    camera_height: float = 1.5,
    metres_per_unit: float | None = None,
    normals_fn=None,
) -> np.ndarray:
    """4x4 similarity from the recon frame to the layout frame (z up, floor z = 0, metres)."""
    r = _rotation_between(cam_up, np.array([0.0, 0.0, 1.0]))
    p = xyz @ r.T
    extent = float(np.ptp(p[:, 2]))
    floor = floor_height(p, centres @ r.T, extent / 200)
    slab = p[np.abs(p[:, 2] - floor) < extent / 100]
    if len(slab) > 100:  # refine "up" with the floor plane's normal
        normal = np.linalg.svd(slab - slab.mean(0), full_matrices=False)[2][2]
        normal *= np.sign(normal[2])
        if normal[2] > np.cos(np.radians(15)):
            r = _rotation_between(normal, np.array([0.0, 0.0, 1.0])) @ r
            p = xyz @ r.T
            floor = floor_height(p, centres @ r.T, extent / 200)
    if normals_fn is not None:
        r = _rot_z(-manhattan_yaw(normals_fn(p))) @ r
    c = centres @ r.T
    if metres_per_unit is None:
        cam_above_floor = float(np.median(c[:, 2]) - floor)
        if cam_above_floor <= 0:
            raise ValueError(
                "cameras are not above the detected floor; pass metres_per_unit"
            )
        metres_per_unit = camera_height / cam_above_floor
    s = metres_per_unit
    t = -s * np.array([c[0, 0], c[0, 1], floor])
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = s * r, t
    return m


def open3d_normals(points: np.ndarray, voxel: float) -> np.ndarray:
    import open3d as o3d

    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points.astype(np.float64)))
    pcd = pcd.voxel_down_sample(voxel)
    pcd.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=4 * voxel, max_nn=30)
    )
    return np.asarray(pcd.normals)


def read_ply(path: Path) -> tuple[np.ndarray, np.ndarray]:
    import open3d as o3d

    pcd = o3d.io.read_point_cloud(str(path))
    return np.asarray(pcd.points), (np.asarray(pcd.colors) * 255).astype(np.uint8)


def load_model() -> tuple[Any, Any]:
    import spatiallm  # noqa: F401  (registers the SpatialLM model classes with transformers)
    import torch
    from spatiallm.model import sonata_encoder
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # shortcut: flash-attn has no torch 2.14 wheel, so Sonata runs its exact non-flash attention
    # path. Build flash-attn from source (TORCH_CUDA_ARCH_LIST=12.0) if Sonata proves too slow.
    if sonata_encoder.flash_attn is None:
        init = sonata_encoder.Sonata.__init__

        def no_flash_init(self, *a, **k):
            init(self, *a, **{**k, "enable_flash": False})

        sonata_encoder.Sonata.__init__ = no_flash_init
    try:
        tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            CHECKPOINT, torch_dtype=torch.bfloat16, local_files_only=True
        )
    except OSError as e:
        raise RuntimeError(
            f"SpatialLM weights {CHECKPOINT} are not downloaded: uv run hf download {CHECKPOINT}"
        ) from e
    model.to("cuda")
    model.set_point_backbone_dtype(torch.float32)
    return tokenizer, model.eval()


# Encoder peak VRAM on the RTX 5090: 100k points 9.6 GiB, 200k 14.1, 300k 18.0, 400k 21.1, 600k OOM.
MAX_POINTS = 300_000
# Points this far below the floor are not in the room (reflections in a shiny floor, lower ground
# outside); left in, SpatialLM floats its walls above the ceiling and finds no furniture.
BELOW_FLOOR = 0.1


def detect(
    tokenizer, model, xyz: np.ndarray, rgb: np.ndarray, detect_type: str = "all",
    categories: list[str] | None = None, seed: int = 0, max_new_tokens: int = 4096,
    max_points: int = MAX_POINTS, attempts: int = 3,
):  # fmt: skip
    """Run SpatialLM on a layout-frame cloud (metres, z up), as upstream inference.py does.
    Points more than BELOW_FLOOR under z = 0 are dropped. Past max_points (after the 2.5 cm voxel
    grid) the cloud is thinned at random, since the encoder's memory grows with the point count.
    Returns (layout, raw text, points in, the seed whose output was used)."""
    import open3d as o3d
    import torch
    from spatiallm import Layout
    from spatiallm.pcd import Compose, cleanup_pcd, get_points_and_colors
    from transformers import set_seed

    num_bins = model.config.point_config["num_bins"]
    grid = Layout.get_grid_size(num_bins)
    keep = xyz[:, 2] > -BELOW_FLOOR
    xyz, rgb = xyz[keep], rgb[keep]
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz.astype(np.float64)))
    pcd.colors = o3d.utility.Vector3dVector(rgb.astype(np.float64) / 255)
    points, colors = get_points_and_colors(cleanup_pcd(pcd, voxel_size=grid))
    if len(points) > max_points:
        keep = np.random.default_rng(seed).choice(
            len(points), max_points, replace=False
        )
        points, colors = points[keep], colors[keep]
    min_extent = points.min(0)
    sample = Compose([
        {"type": "PositiveShift"},
        {"type": "NormalizeColor"},
        {"type": "GridSample", "grid_size": grid, "hash_type": "fnv", "mode": "test", "keys": ("coord", "color"),
             "return_grid_coord": True, "max_grid_coord": num_bins},
    ])({"name": "pcd", "coord": points.copy(), "color": colors.copy()})  # fmt: skip
    cloud = np.concatenate(
        [sample["grid_coord"], sample["coord"], sample["color"]], axis=1
    )

    prompt = PROMPTS[detect_type]
    if detect_type != "arch" and categories:
        prompt = prompt.replace("boxes", ", ".join(categories))
    template = (Path(spatiallm_root()) / "code_template.txt").read_text()
    conversation = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": f"<|point_start|><|point_pad|><|point_end|>{prompt} "
                                    f"The reference code is as followed: {template}"},
    ]  # fmt: skip
    input_ids = tokenizer.apply_chat_template(
        conversation, add_generation_prompt=True, return_tensors="pt"
    ).to(model.device)
    # Upstream samples (temperature 0.6); a fixed seed makes reruns repeatable. Some seeds loop
    # (the same walls over and over) until max_new_tokens: then the next seed is tried.
    for used in range(seed, seed + attempts):
        set_seed(used)
        with torch.no_grad():
            out = model.generate(
                input_ids=input_ids, point_clouds=torch.as_tensor(cloud[None]),
                max_new_tokens=max_new_tokens, do_sample=True, use_cache=True,
                temperature=0.6, top_p=0.95, top_k=10, num_beams=1,
            )  # fmt: skip
        if out.shape[1] - input_ids.shape[1] < max_new_tokens:
            break
    text = tokenizer.decode(out[0, input_ids.shape[1] :], skip_special_tokens=True)
    layout = Layout(text)
    layout.undiscretize_and_unnormalize(num_bins=num_bins)
    layout.translate(min_extent)
    return layout, text, len(points), used


def spatiallm_root() -> Path:
    import spatiallm

    return Path(spatiallm.__file__).resolve().parents[1]


def layout_to_json(layout) -> dict[str, list[dict]]:
    """SpatialLM entities -> plain JSON in the layout frame (metres, z up, yaw in radians)."""
    f = float
    return {
        "walls": [
            {"id": w.id, "a": [f(w.ax), f(w.ay), f(w.az)], "b": [f(w.bx), f(w.by), f(w.bz)],
             "height": f(w.height), "thickness": f(w.thickness)}
            for w in layout.walls
        ],
        "doors": [
            {"id": d.id, "wall_id": d.wall_id, "center": [f(d.position_x), f(d.position_y), f(d.position_z)],
             "width": f(d.width), "height": f(d.height)}
            for d in layout.doors
        ],
        "windows": [
            {"id": d.id, "wall_id": d.wall_id, "center": [f(d.position_x), f(d.position_y), f(d.position_z)],
             "width": f(d.width), "height": f(d.height)}
            for d in layout.windows
        ],
        "boxes": [
            {"id": b.id, "category": b.class_name,
             "center": [f(b.position_x), f(b.position_y), f(b.position_z)],
             "yaw": f(b.angle_z), "size": [f(b.scale_x), f(b.scale_y), f(b.scale_z)]}
            for b in layout.bboxes
        ],
    }  # fmt: skip


def write_layout(
    path: Path, layout_json: dict, transform: np.ndarray, meta: dict
) -> None:
    path.write_text(
        json.dumps(
            {
                "frame": "layout: z up, floor at z = 0, metres (scale estimated, see `scale`), walls "
                "along x/y; origin below the first camera",
                "recon_to_layout": transform.tolist(),
                "scale": float(np.cbrt(np.linalg.det(transform[:3, :3]))),
                **meta,
                **layout_json,
            },
            indent=2,
        )
    )
