"""Apple RoomPlan USDZ -> a survey (the layout dict calibrate.py reads).

RoomPlan exports each wall, door, window and opening as a box-like prim named Wall0, Door0,
Window0, Opening0 (inside group prims such as Wall_grp). Each one's world bounding box gives an
oriented box: its long horizontal axis is the wall line, its vertical extent the height. USD's
y-up frame becomes the survey's right-handed z-up frame, with the floor (the lowest wall bottom)
at z = 0. Openings attach to the nearest parallel wall.

shortcut: written against RoomPlan's documented export structure, not checked on a scan from a
device yet; a scan with other prim names imports no walls and says so.
"""

import re
from pathlib import Path

import numpy as np

NAME = re.compile(r"(wall|door|window|opening)[_\d]*", re.IGNORECASE)
Y_UP_TO_Z_UP = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])  # (x, y, z) -> (x, -z, y)


def _boxes(path: Path) -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    """(kind, centre, unit axes (3, 3) as rows, extents (3,)) per matched prim, z up, metres."""
    from pxr import Gf, Usd, UsdGeom

    stage = Usd.Stage.Open(str(path))
    if stage is None:
        raise ValueError(f"cannot read {path.name} as USD")
    mpu = UsdGeom.GetStageMetersPerUnit(stage) or 1.0
    conv = (
        Y_UP_TO_Z_UP if UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.y else np.eye(3)
    )
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    taken: list = []
    out = []
    for prim in stage.Traverse():
        m = NAME.fullmatch(prim.GetName())
        if not m or not prim.IsA(UsdGeom.Imageable):
            continue
        if any(prim.GetPath().HasPrefix(p) for p in taken):  # a part of a matched prim
            continue
        box = cache.ComputeWorldBound(prim)
        rng = box.GetRange()
        if rng.IsEmpty():
            continue
        taken.append(prim.GetPath())
        mat = box.GetMatrix()
        lo, hi = np.array(rng.GetMin()), np.array(rng.GetMax())
        centre = np.array(mat.Transform(Gf.Vec3d(*((lo + hi) / 2))))
        axes = np.array([mat.TransformDir(Gf.Vec3d(*e)) for e in np.eye(3)])
        norms = np.linalg.norm(axes, axis=1)
        ext = (hi - lo) * norms * mpu
        out.append(
            (
                m.group(1).lower(),
                conv @ centre * mpu,
                (axes / norms[:, None]) @ conv.T,
                ext,
            )
        )
    return out


def _segment(centre: np.ndarray, axes: np.ndarray, ext: np.ndarray):
    """(a, b, height, thickness, bottom z) of an upright oriented box."""
    up = int(np.abs(axes[:, 2]).argmax())
    side = [i for i in range(3) if i != up]
    long, short = sorted(side, key=lambda i: -ext[i])
    u = axes[long][:2] / np.linalg.norm(axes[long][:2])
    half = u * ext[long] / 2
    return (
        centre[:2] - half,
        centre[:2] + half,
        float(ext[up]),
        float(ext[short]),
        float(centre[2] - ext[up] / 2),
    )


def _off(w: dict, mid: np.ndarray, u: np.ndarray) -> float:
    """Distance from an opening's centre to wall w, infinite unless they are parallel."""
    wa, wb = np.array(w["a"][:2]), np.array(w["b"][:2])
    d = wb - wa
    t = np.clip((mid - wa) @ d / (d @ d), 0, 1)
    parallel = abs(float(np.cross(u, d / np.linalg.norm(d)))) < 0.2
    return float(np.linalg.norm(wa + t * d - mid)) if parallel else float("inf")


def load_roomplan(path: Path) -> dict:
    boxes = _boxes(path)
    walls = [(_segment(c, ax, ext)) for kind, c, ax, ext in boxes if kind == "wall"]
    if not walls:
        raise ValueError(
            f"{path.name}: no RoomPlan walls (prims named Wall0, Wall1, ...)"
        )
    floor = min(w[4] for w in walls)
    layout: dict = {
        "frame": "RoomPlan scan: z up, floor at z = 0, metres",
        "walls": [
            {"id": i, "a": [*map(float, a), 0.0], "b": [*map(float, b), 0.0], "height": h, "thickness": t}
            for i, (a, b, h, t, _) in enumerate(walls)
        ],
        "doors": [], "windows": [], "boxes": [],
    }  # fmt: skip
    for kind, c, ax, ext in boxes:
        if kind == "wall":
            continue
        a, b, h, _, bottom = _segment(c, ax, ext)
        mid, u = (a + b) / 2, (b - a) / np.linalg.norm(b - a)

        offs = [_off(w, mid, u) for w in layout["walls"]]
        if not np.isfinite(min(offs)):
            continue
        wall = layout["walls"][int(np.argmin(offs))]
        layout["windows" if kind == "window" else "doors"].append({
            "id": len(layout["doors"]) + len(layout["windows"]), "wall_id": wall["id"],
            "center": [float(mid[0]), float(mid[1]), bottom - floor + h / 2],
            "width": float(np.linalg.norm(b - a)), "height": h,
        })  # fmt: skip
    return layout
