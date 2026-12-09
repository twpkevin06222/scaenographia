"""Register the video reconstruction to the floor plan: 2D similarity (scale, yaw, translation),
found by a robust chamfer search and refined with trimmed ICP.

Both sides are wall centre lines sampled as 2D points: the plan's walls (scene.json, metres) and
SpatialLM's walls (layout.json, layout frame: z up, roughly metric, walls along x/y). The video
usually covers only part of the house, so the cost is one-directional: video -> nearest plan wall.

The plan frame is x east, y south (down the image), z up, i.e. mirrored with respect to the
right-handed layout frame, so layout -> plan is  p = s R(theta) F q + t  with F = diag(1, -1).
Layout yaw was already snapped to the walls, so theta starts from the four right angles; scale
starts from a range around 1 (the layout's metric scale is a camera-height estimate).
"""

from pathlib import Path

import numpy as np
import shapely
from scipy.spatial import cKDTree

FLIP = np.diag([1.0, -1.0])

# SpatialLM box category (third_party/SpatialLM/inference.py) -> catalogue model. The viewer
# stretches a model to its box, so one closed-cabinet model serves every cabinet type.
# Unlisted categories (curtain, carpet, tv, painting, appliances, ...) stay boxes.
SPATIALLM_TO_CATALOG = {
    "sofa": "sofa", "combination_sofa": "sofa",
    "chair": "dining_chair", "dining_chair": "dining_chair", "bar_chair": "dining_chair",
    "bed": "bed_double", "multifunctional_combination_bed": "bed_double",
    "nightstand": "nightstand", "side_table": "nightstand",
    "wardrobe": "wardrobe", "sideboard": "wardrobe", "cupboard": "wardrobe", "shoe_cabinet": "wardrobe",
    "entrance_cabinet": "wardrobe", "decorative_cabinet": "wardrobe", "wine_cabinet": "wardrobe",
    "bathroom_cabinet": "wardrobe", "wall_cabinet": "wardrobe",
    "tv_cabinet": "tv_stand", "coffee_table": "coffee_table",
    "dining_table": "dining_table", "dining_table_combination": "dining_table",
    "desk": "desk", "dressing_table": "desk", "bookcase": "bookshelf",
    "floor-standing_lamp": "floor_lamp", "plants": "plant", "potted_bonsai": "plant",
}  # fmt: skip


def sample_segments(
    segments: list[tuple[np.ndarray, np.ndarray]], step: float = 0.05
) -> np.ndarray:
    """Points every `step` metres along 2D segments (a, b)."""
    pts = []
    for a, b in segments:
        n = max(int(np.linalg.norm(b - a) / step), 1)
        pts.append(a + (b - a) * np.linspace(0, 1, n + 1)[:, None])
    return np.concatenate(pts) if pts else np.empty((0, 2))


def _rot(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def apply(params, q: np.ndarray) -> np.ndarray:
    s, theta, t = params
    return s * q @ (_rot(theta) @ FLIP).T + t


def _icp(tree, plan, q, params, trims=(0.5, 0.3, 0.15), iters=15, fixed_scale=False):
    """Trimmed ICP for a 2D similarity q -> plan (q already mirrored), with a shrinking inlier
    radius so it can close the coarse search's grid error."""
    s, theta, t = params
    for trim in trims:
        for _ in range(iters):
            d, idx = tree.query(s * q @ _rot(theta).T + t)
            ok = d < trim
            if ok.sum() < 10:
                return s, theta, t
            a, b = q[ok], plan[idx[ok]]
            ma, mb = a.mean(0), b.mean(0)
            u, sig, vt = np.linalg.svd((b - mb).T @ (a - ma) / len(a))
            sign = np.diag([1.0, np.sign(np.linalg.det(u @ vt)) or 1.0])
            r = u @ sign @ vt
            if not fixed_scale:
                s = float(np.trace(np.diag(sig) @ sign) / ((a - ma) ** 2).sum(1).mean())
            theta = float(np.arctan2(r[1, 0], r[0, 0]))
            t = mb - s * r @ ma
    return s, theta, t


# Layout scale comes from an assumed camera height (~10% error) and the plan is calibrated, so a
# true fit lands near 1; ICP drifting outside the searched range means it locked onto the wrong walls.
SCALE_RANGE = (0.7, 1.4)
CAMERA_MARGIN = 1.0  # metres around the plan's walls that still count as inside
# Video walls beyond the plan's outline (porches, gardens, neighbours seen through glass) are not
# scored: the plan cannot contain them. The margin keeps the plan's own outer walls in.
OUTLINE_MARGIN = 0.3


def candidates(
    video_pts: np.ndarray, plan_pts: np.ndarray, scales=None, grid: float = 0.4, cap: float = 0.5,
    yaws=None, accept=None, fixed_scale: bool = False,
) -> list[tuple[float, tuple]]:  # fmt: skip
    """Refined fits (mean capped chamfer, (s, theta, t)) taking 2D video wall points onto plan
    wall points: a coarse search over yaws (default the four right angles), scales and
    translations, the best few refined by trimmed ICP. accept(params) -> bool: a hint a fit must
    satisfy (then every coarse candidate is refined, not just the best 12); fixed_scale: keep
    each candidate's scale through ICP (pass scales=[1.0] for a metric scan)."""
    if len(video_pts) < 20 or len(plan_pts) < 20:
        raise ValueError(
            "not enough wall geometry to register (need walls in both plan and video)"
        )
    scales = np.geomspace(*SCALE_RANGE, 9) if scales is None else scales
    tree = cKDTree(plan_pts)
    q_all = video_pts @ FLIP.T
    q = q_all[:: max(len(q_all) // 300, 1)]  # coarse search on <= ~300 points
    lo, hi = plan_pts.min(0), plan_pts.max(0)
    centres = np.stack(
        np.meshgrid(
            np.arange(lo[0], hi[0] + grid, grid), np.arange(lo[1], hi[1] + grid, grid)
        ),
        -1,
    ).reshape(-1, 2)
    coarse = []
    for theta in np.radians([0, 90, 180, 270]) if yaws is None else yaws:
        for s in scales:
            moved = s * q @ _rot(theta).T
            offsets = centres - moved.mean(0)  # the video's centroid on each grid cell
            d, _ = tree.query(
                (moved[None] + offsets[:, None]).reshape(-1, 2),
                distance_upper_bound=cap,
            )
            costs = np.minimum(d, cap).reshape(len(offsets), -1).mean(1)
            for i in np.argsort(costs)[:3]:
                coarse.append((costs[i], s, theta, offsets[i]))
    coarse.sort(key=lambda c: c[0])
    fits = []
    for _, s, theta, t in coarse if accept else coarse[:12]:
        params = _icp(tree, plan_pts, q_all, (s, theta, t), fixed_scale=fixed_scale)
        if accept and not accept(params):
            continue
        d, _ = tree.query(
            params[0] * q_all @ _rot(params[1]).T + params[2], distance_upper_bound=cap
        )
        fits.append((float(np.minimum(d, cap).mean()), params))
    if not fits:
        raise ValueError("no registration satisfies the hint")
    return fits


def runner_up(
    fits: list[tuple[float, tuple]], best: tuple, video_pts: np.ndarray
) -> float | None:
    """The lowest cost of a fit that places the video differently from `best` (its centre over
    0.5 m away, turned over 10 degrees or scaled over 5%): close to the best cost means the walls alone cannot
    tell where the video is, e.g. a rectangular room fits turned 180 degrees too."""
    centre = video_pts.mean(0) @ FLIP.T

    def pose(prm) -> tuple[np.ndarray, float]:
        return prm[0] * _rot(prm[1]) @ centre + prm[2], prm[1]

    c0, y0, s0 = *pose(best), best[0]
    costs = [
        cost for cost, prm in fits
        for c, y in [pose(prm)]
        if np.linalg.norm(c - c0) > 0.5 or abs((y - y0 + np.pi) % (2 * np.pi) - np.pi) > np.radians(10)
        or abs(np.log(prm[0] / s0)) > 0.05
    ]  # fmt: skip
    return min(costs) if costs else None


def register(
    video_pts: np.ndarray, plan_pts: np.ndarray, scales=None, grid: float = 0.4, cap: float = 0.5,
    inlier: float = 0.15,
) -> dict:  # fmt: skip
    """Best (s, theta, t) taking 2D video wall points onto plan wall points, with fit metrics."""
    fits = candidates(video_pts, plan_pts, scales, grid, cap)
    best = min(fits, key=lambda f: f[0])
    return fit_metrics(best[1], video_pts, plan_pts, cap, inlier)


def fit_metrics(params, video_pts: np.ndarray, plan_pts: np.ndarray, cap: float = 0.5,
                inlier: float = 0.15) -> dict:  # fmt: skip
    """How well (s, theta, t) puts the video's wall points on the plan's."""
    s, theta, t = params
    tree = cKDTree(plan_pts)
    moved = apply((s, theta, t), video_pts)
    d, _ = tree.query(moved, distance_upper_bound=cap)
    cost = float(np.minimum(d, cap).mean())
    # shortcut: convex hull, so a courtyard or the inside of an L counts as on the plan; use the
    # rooms' union if that lets outdoor walls through.
    outline = shapely.MultiPoint(plan_pts).convex_hull.buffer(OUTLINE_MARGIN)
    inside = shapely.contains_xy(outline, moved[:, 0], moved[:, 1])
    d, _ = tree.query(moved[inside]) if inside.any() else (np.full(1, np.inf), None)
    return {
        "scale": s, "yaw_deg": float(np.degrees(theta)), "translation": np.asarray(t).tolist(),
        "chamfer_m": cost, "inlier_ratio": float((d < inlier).mean()), "median_residual_m": float(np.median(d)),
        "outside_ratio": float(1 - inside.mean()),
    }  # fmt: skip


def layout_to_plan_matrix(s: float, theta: float, t) -> np.ndarray:
    """4x4 for layout (x, y, z up) -> plan (x east, y south, z up): mirrored 2D similarity, z * s."""
    m = np.eye(4)
    m[:2, :2] = s * _rot(theta) @ FLIP
    m[2, 2] = s
    m[:2, 3] = t
    return m


def _video_openings(layout: dict, params) -> list[dict]:
    """SpatialLM's doors and windows on the plan: a segment along their wall, plus metric size."""
    s = params[0]
    walls = {w.get("id"): w for w in layout["walls"]}
    out = []
    for kind in ("door", "window"):
        for o in layout.get(f"{kind}s", []):
            w = walls.get(o["wall_id"])
            if w is None:
                continue
            a, b = np.array(w["a"][:2]), np.array(w["b"][:2])
            if np.linalg.norm(b - a) < 1e-6:
                continue
            u = (b - a) / np.linalg.norm(b - a)
            c = np.array(o["center"][:2])
            p0, p1 = apply(
                params, np.array([c - u * o["width"] / 2, c + u * o["width"] / 2])
            )
            out.append({
                "type": kind, "segment": [*map(float, p0), *map(float, p1)], "width": float(s * o["width"]),
                "height": float(s * o["height"]), "sill": float(max(0.0, s * (o["center"][2] - o["height"] / 2))),
            })  # fmt: skip
    return out


class RegistrationRejected(ValueError):
    """A fit that failed a reliability check; `fit` still holds it, for the editor to show."""

    def __init__(self, message: str, fit: dict):
        super().__init__(message)
        self.fit = fit


def register_scene(scene, layout: dict, centres: np.ndarray, names: list[str], times: dict[str, float],
                   min_inliers: float = 0.5, min_cameras_inside: float = 0.8, max_outside: float = 0.5):  # fmt: skip
    """Register the video to `scene`'s walls; return (scene with capture + video objects, fit):
    fit is the metrics plus the video's walls and camera path on the plan. An unreliable fit raises
    RegistrationRejected, which carries the same fit.

    capture.T_video_to_plan maps the recon (VGGT) frame to the plan; the trajectory is the camera
    centres on the plan with their keyframe time; frame_index is the keyframe number (from
    frames/NNNNNN.jpg). SpatialLM boxes become objects with source "video" (with a catalogue model where one fits), replacing earlier ones.
    """
    from shapely.geometry import Point, Polygon

    from scaenographia.placement.solver import load_catalog
    from scaenographia.scene.legacy import Capture, SceneObject

    if not scene.walls:
        raise ValueError(
            "the plan has no walls: run vectorize_floorplan (and calibrate) first"
        )
    video = sample_segments(
        [(np.array(w["a"][:2]), np.array(w["b"][:2])) for w in layout["walls"]]
    )
    plan = sample_segments([(np.array(w.a), np.array(w.b)) for w in scene.walls])
    metrics = register(video, plan)
    s, theta, t = (
        metrics["scale"],
        np.radians(metrics["yaw_deg"]),
        np.array(metrics["translation"]),
    )
    to_plan = layout_to_plan_matrix(s, theta, t)
    t_video = to_plan @ np.array(layout["recon_to_layout"])
    cams = np.c_[centres, np.ones(len(centres))] @ t_video.T
    lo, hi = plan.min(0) - CAMERA_MARGIN, plan.max(0) + CAMERA_MARGIN
    metrics["cameras_inside"] = float(
        ((cams[:, :2] >= lo) & (cams[:, :2] <= hi)).all(1).mean()
    )
    ends = [
        apply((s, theta, t), np.array([w["a"][:2], w["b"][:2]]))
        for w in layout["walls"]
    ]
    fit = (
        metrics
        | {  # what the editor draws over the plan, accepted or not
            "video_walls": [[*map(float, a), *map(float, b)] for a, b in ends],
            "video_openings": _video_openings(layout, (s, theta, t)),
            "cameras": cams[:, :2].round(3).tolist(),
        }
    )
    if metrics["inlier_ratio"] < min_inliers:
        raise RegistrationRejected(
            f"registration is unreliable: only {metrics['inlier_ratio']:.0%} of the video's wall points lie "
            f"within 15 cm of a plan wall, ignoring walls outside the plan (median residual {metrics['median_residual_m']:.2f} m). Check the "
            "plan's calibration and walls, whether the plan is mirrored, or pass min_inliers to accept it.",
            fit,
        )
    if metrics["outside_ratio"] > max_outside:
        raise RegistrationRejected(
            f"registration is unreliable: {metrics['outside_ratio']:.0%} of the video's walls land outside "
            "the plan. Check whether the plan is mirrored, trim outdoor footage, or pass max_outside to accept it.",
            fit,
        )
    if not SCALE_RANGE[0] <= s <= SCALE_RANGE[1]:
        raise RegistrationRejected(
            f"registration is unreliable: it needs scale {s:.2f}, outside {SCALE_RANGE}. Check the plan's "
            "calibration, the layout's camera_height, and whether the plan is mirrored.",
            fit,
        )
    if metrics["cameras_inside"] < min_cameras_inside:
        raise RegistrationRejected(
            f"registration is unreliable: only {metrics['cameras_inside']:.0%} of the camera path lies on the "
            "plan. Trim outdoor footage (extract_frames start/end), check whether the plan is mirrored, or "
            "pass min_cameras_inside to accept it.",
            fit,
        )
    capture = Capture(
        T_video_to_plan=t_video.tolist(),
        trajectory=[
            (float(x), float(y), times[n])
            for (x, y, _, _), n in zip(cams, names, strict=True)
        ],
        frame_index=[int(Path(n).stem) for n in names],
    )

    catalog = load_catalog()
    rooms = [(r.id, Polygon(r.polygon)) for r in scene.rooms]
    objects = [o for o in scene.objects if o.source != "video"]
    taken = {o.id for o in objects}
    for b in layout["boxes"]:
        c = np.array(b["center"])
        x, y = apply((s, theta, t), c[None, :2])[0]
        size = s * np.array(b["size"])
        if (size <= 0).any():
            continue
        n = 1
        while f"video-{b['category']}-{n}" in taken:
            n += 1
        taken.add(oid := f"video-{b['category']}-{n}")
        room = next((rid for rid, poly in rooms if poly.contains(Point(x, y))), None)
        objects.append(SceneObject(
            id=oid, category=b["category"], room_id=room, source="video",
            asset=(item.glb if (item := catalog.get(SPATIALLM_TO_CATALOG.get(b["category"], ""))) else None),
            pos=(float(x), float(y), max(0.0, s * (c[2] - b["size"][2] / 2))),
            yaw_deg=float(np.degrees(theta - b["yaw"]) % 360), bbox=tuple(float(v) for v in size),
        ))  # fmt: skip
    return scene.model_copy(update={"capture": capture, "objects": objects}), fit
