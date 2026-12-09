"""Plan calibration: register a survey of the built house to the plan, measure where they differ,
and turn the differences the user accepts into as-built corrections.

A survey is a layout dict as spatiallm_layout writes it (layout/layout.json), from a video
walkthrough or an Apple RoomPlan scan (roomplan.py): right-handed, z up, floor at z = 0, metres;
walls {id, a, b, height}, doors and windows {wall_id, center, width, height}. register.py takes
it onto the plan with a mirrored 2D similarity.

Scale: the fit's scale is solved against the plan, so lengths are measured relative to the plan's
overall scale. A plan drawn uniformly 3% too big does not show up; one wall drawn wrong does.

Nothing here edits a scene: accept() turns the chosen measurements into ops, writes the result as
a new base version and rebases the variants of the old base onto it.
"""

import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import numpy as np
import shapely
from pydantic import Field

from scaenographia import variant_store
from scaenographia.design.ops import (
    MoveWall,
    Op,
    OpError,
    SetWallHeight,
    UpdateOpening,
)
from scaenographia.design.variants import OP, replay, resolve
from scaenographia.geometry.joins import SNAP, project
from scaenographia.reconstruction.register import (
    FLIP,
    SCALE_RANGE,
    _rot,  # pyright: ignore[reportPrivateUsage]
    _video_openings,  # pyright: ignore[reportPrivateUsage]
    apply,
    candidates,
    fit_metrics,
    runner_up,
    sample_segments,
)
from scaenographia.scene.models import Model, Point2, Scene, Wall
from scaenographia.scene.resolved import ResolvedScene
from scaenographia.storage import project_dir

TOL = 0.03  # metres: a smaller difference is measured but not listed as one
MIN_INLIERS = 0.5  # share of survey wall points within 15 cm of a plan wall
# metres of mean chamfer: a different pose this close to the best one makes the fit ambiguous
AMBIGUOUS = 0.01
OPENING_WEIGHT = (
    0.1  # added per metre (capped at 1) a survey opening lands from a plan one
)
FRONT_DOOR_RADIUS = (
    2.0  # metres: the walkthrough's first camera must be this close to a door
)
PARALLEL = math.sin(math.radians(8))
FILE = "calibration/calibration.json"
CLOUD = "calibration/points_plan.ply"

Params = tuple[float, float, np.ndarray]  # s, theta, t: see register.apply
Kind = Literal[
    "wall_length", "ceiling_height", "opening_offset", "opening_width", "sill_height",
    "head_height",
]  # fmt: skip


class EndMove(Model):
    """One wall end moved by a wall_length correction."""

    wall_id: str
    end: Literal["a", "b"]
    to: Point2


class Measurement(Model):
    id: str
    kind: Kind
    target_id: str = Field(description="The wall, room or opening measured.")
    label: str
    plan: float
    measured: float
    confidence: float = Field(ge=0, le=1)
    differs: bool = Field(description=f"|measured - plan| >= {TOL} m")
    at: list[Point2] = Field(
        description="Where to highlight it: a segment, or a room outline."
    )
    moves: list[EndMove] = Field(
        default_factory=list, description="wall_length: where the wall run's ends go."
    )


class Fit(Model):
    method: Literal["search", "front_door", "pairs"]
    scale: float
    yaw_deg: float
    translation: Point2
    chamfer_m: float
    inlier_ratio: float
    median_residual_m: float
    outside_ratio: float
    reliable: bool
    reason: str | None = None


class CameraPoint(Model):
    x: float
    y: float
    t: float
    file: str


class Calibration(Model):
    source: Literal["video", "roomplan"]
    base_version: int
    fit: Fit
    survey_walls: list[tuple[Point2, Point2]] = Field(
        description="The survey's walls on the plan, under this fit."
    )
    measurements: list[Measurement]
    cameras: list[CameraPoint] = Field(default_factory=list)
    cloud: str | None = Field(
        None, description="Registered point cloud in plan coordinates (PLY)."
    )


# Registration ------------------------------------------------------------------------------


def manhattan_angle(segments: np.ndarray) -> float:
    """Dominant wall direction modulo 90 degrees, in radians: the length-weighted mean of
    4 * angle, so walls at 0 and 90 degrees agree."""
    d = segments[:, 1] - segments[:, 0]
    ang, w = np.arctan2(d[:, 1], d[:, 0]), np.hypot(d[:, 0], d[:, 1])
    return float(
        np.arctan2((w * np.sin(4 * ang)).sum(), (w * np.cos(4 * ang)).sum()) / 4
    )


def similarity_from_pairs(src: np.ndarray, dst: np.ndarray) -> Params:
    """(s, theta, t) with apply(params, src) ~ dst, least squares over 2+ point pairs."""
    a, b = np.asarray(src, float) @ FLIP.T, np.asarray(dst, float)
    if len(a) < 2 or len(a) != len(b):
        raise ValueError("need 2 or 3 point pairs")
    ma, mb = a.mean(0), b.mean(0)
    var = ((a - ma) ** 2).sum(1).mean()
    if var < 1e-6:
        raise ValueError("the picked points coincide")
    u, sig, vt = np.linalg.svd((b - mb).T @ (a - ma) / len(a))
    sign = np.diag([1.0, np.sign(np.linalg.det(u @ vt)) or 1.0])
    r = u @ sign @ vt
    s = float(np.trace(np.diag(sig) @ sign) / var)
    return s, float(np.arctan2(r[1, 0], r[0, 0])), mb - s * r @ ma


def to_survey(params: Params, p: np.ndarray) -> np.ndarray:
    """Inverse of apply(): plan points -> survey xy."""
    s, theta, t = params
    return (np.asarray(p, float) - t) / s @ (_rot(theta) @ FLIP)


def survey_segments(layout: dict) -> np.ndarray:
    return np.array([[w["a"][:2], w["b"][:2]] for w in layout["walls"]], float).reshape(
        -1, 2, 2
    )


def _family(opening_type: str) -> str:
    return "window" if opening_type == "window" else "door"


def _along(w: Wall) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a, b = np.array(w.a), np.array(w.b)
    u = (b - a) / w.length
    return a, u, np.array([-u[1], u[0]])


def front_doors(scene: Scene) -> list[np.ndarray]:
    """Door centres on exterior walls, else every door's."""
    walls = {w.id: w for w in scene.walls}
    doors = [o for o in scene.openings if _family(o.type) == "door"]
    outer = [o for o in doors if walls[o.wall_id].kind == "exterior"] or doors
    out = []
    for o in outer:
        a, u, _ = _along(walls[o.wall_id])
        out.append(a + u * (o.offset + o.width / 2))
    return out


def plan_faces(scene: Scene) -> list[tuple[np.ndarray, np.ndarray]]:
    """Both faces of every plan wall, as segments."""
    out = []
    for w in scene.walls:
        a, u, n = _along(w)
        b = a + u * w.length
        out += [
            (a + n * w.thickness / 2, b + n * w.thickness / 2),
            (a - n * w.thickness / 2, b - n * w.thickness / 2),
        ]
    return out


def opening_miss(scene: Scene, layout: dict, params: Params) -> float:
    """Mean distance (capped at 1 m) from each survey opening's centre to the nearest plan
    opening of the same family (door or window); 0 without survey openings."""
    walls = {w.id: w for w in scene.walls}
    plan: dict[str, list[np.ndarray]] = {"door": [], "window": []}
    for o in scene.openings:
        a, u, _ = _along(walls[o.wall_id])
        plan[_family(o.type)].append(a + u * (o.offset + o.width / 2))
    misses = []
    for v in _video_openings(layout, params):
        mid = (np.array(v["segment"][:2]) + np.array(v["segment"][2:])) / 2
        misses.append(
            min([1.0, *(float(np.linalg.norm(mid - c)) for c in plan[v["type"]])])
        )
    return float(np.mean(misses)) if misses else 0.0


def register_survey(
    scene: Scene, layout: dict, start: np.ndarray | None = None,
    pairs: tuple[np.ndarray, np.ndarray] | None = None, metric: bool = False,
) -> tuple[Params, Fit]:  # fmt: skip
    """Survey -> plan. pairs (survey xy, plan xy) fix it directly; otherwise a chamfer search
    over the Manhattan yaws (survey's dominant wall direction onto the plan's) refined by ICP,
    with openings breaking ties (a rectangular room fits turned 180 degrees too).
    Survey walls are surfaces, so they are matched to both faces of each plan wall, not its
    centre line: an outer wall shows only its inner face, which would otherwise bias the scale.
    start: the walkthrough's first camera (survey xy), for the "video starts at the front door"
    hint. metric: the survey is to scale (a RoomPlan LiDAR scan), so the fit keeps scale 1."""
    segs = survey_segments(layout)
    plan_segs = np.array([[w.a, w.b] for w in scene.walls], float).reshape(-1, 2, 2)
    video, plan = sample_segments(list(segs)), sample_segments(plan_faces(scene))
    gap = None  # how much worse the best differently placed fit is
    if pairs is not None:
        params, method = similarity_from_pairs(*pairs), "pairs"
    else:
        offset = manhattan_angle(plan_segs) - manhattan_angle(segs @ FLIP.T)
        accept: Callable[[Params], bool] | None = None
        method = "search"
        if start is not None:
            doors = front_doors(scene)
            if not doors:
                raise ValueError("front-door hint: the plan has no door")

            def accept(prm: Params) -> bool:
                p = apply(prm, start[None])[0]
                return (
                    min(float(np.linalg.norm(p - d)) for d in doors) < FRONT_DOOR_RADIUS
                )

            method = "front_door"
        fits = candidates(
            video, plan, scales=np.array([1.0]) if metric else None, accept=accept,
            yaws=offset + np.radians([0, 90, 180, 270]), fixed_scale=metric,
        )  # fmt: skip
        scored = [
            (cost + OPENING_WEIGHT * opening_miss(scene, layout, prm), prm)
            for cost, prm in fits
        ]
        score, params = min(scored, key=lambda f: f[0])
        if (other := runner_up(scored, params, video)) is not None:
            gap = other - score
    m = fit_metrics(params, video, plan)
    s = params[0]
    reason = None
    if m["inlier_ratio"] < MIN_INLIERS:
        reason = (
            f"only {m['inlier_ratio']:.0%} of the survey's walls lie within 15 cm of a plan wall: "
            "try the front-door hint or pick 2-3 matching points"
        )
    elif gap is not None and gap < AMBIGUOUS:
        reason = (
            "the survey fits the plan almost as well in another place or orientation: "
            "use the front-door hint or pick 2-3 matching points"
        )
    elif not SCALE_RANGE[0] <= s <= SCALE_RANGE[1]:
        reason = f"the fit needs scale {s:.2f}, outside {SCALE_RANGE}: pick 2-3 matching points"
    fit = Fit(
        method=method, scale=s, yaw_deg=math.degrees(params[1]),
        translation=(float(params[2][0]), float(params[2][1])), chamfer_m=m["chamfer_m"],
        inlier_ratio=m["inlier_ratio"], median_residual_m=m["median_residual_m"],
        outside_ratio=m["outside_ratio"], reliable=reason is None, reason=reason,
    )  # fmt: skip
    return params, fit


# Measurement -------------------------------------------------------------------------------


def _joint(scene: Scene, w: Wall, end: Literal["a", "b"]) -> float:
    """Half the thickness of a wall meeting w's end at an angle: a survey wall is a wall's face,
    so it stops that much short of the centre-line corner."""
    p = getattr(w, end)
    half = 0.0
    for o in scene.walls:
        if o.id == w.id:
            continue
        t, _, off = project(p, o.a, o.b)
        _, u, _ = _along(w)
        _, v, _ = _along(o)
        if (
            off <= SNAP
            and -SNAP <= t <= o.length + SNAP
            and abs(float(np.cross(u, v))) > PARALLEL
        ):
            half = max(half, o.thickness / 2)
    return half


def _measure(
    kind: Kind, target: str, label: str, plan: float, measured: float, confidence: float,
    at: list[Point2],
) -> Measurement:  # fmt: skip
    return Measurement(
        id=f"{kind}:{target}", kind=kind, target_id=target, label=label, plan=round(plan, 3),
        measured=round(measured, 3), confidence=round(float(np.clip(confidence, 0, 1)), 2),
        differs=abs(measured - plan) >= TOL, at=at,
    )  # fmt: skip


def _pt(p: np.ndarray) -> Point2:
    return (round(float(p[0]), 4), round(float(p[1]), 4))


def wall_runs(scene: Scene) -> list[list[Wall]]:
    """Chains of plan walls that continue one another (parallel, collinear within 5 cm, ends
    meeting): one straight wall as built, which a vectorized plan often splits into pieces.
    A clean plan's runs are single walls."""
    walls = scene.walls
    parent = list(range(len(walls)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, w in enumerate(walls):
        a, u, n = _along(w)
        for j in range(i + 1, len(walls)):
            o = walls[j]
            _, v, _ = _along(o)
            if abs(float(np.cross(u, v))) > math.sin(math.radians(2)):
                continue
            if max(abs(float((np.array(p) - a) @ n)) for p in (o.a, o.b)) > 0.05:
                continue
            if min(math.dist(p, q) for p in (w.a, w.b) for q in (o.a, o.b)) <= SNAP:
                parent[find(j)] = find(i)
    groups: dict[int, list[Wall]] = {}
    for i, w in enumerate(walls):
        groups.setdefault(find(i), []).append(w)
    return list(groups.values())


def measure_walls(
    scene: Scene, survey: np.ndarray, quality: float
) -> list[Measurement]:
    """Each wall run's length (see wall_runs) from the survey walls along it (parallel, within
    half its thickness + 25 cm, mostly overlapping it). A run the survey sees only part of (an
    end more than 60 cm from the plan's) is not measured. The correction moves the run's two
    outer ends along its line."""
    out = []
    for run in wall_runs(scene):
        ref = max(run, key=lambda w: w.length)
        a, u, n = _along(ref)
        thick = max(w.thickness for w in run)
        ends = [
            (float((np.array(getattr(w, e)) - a) @ u), w, e)
            for w in run
            for e in ("a", "b")
        ]
        lo, hi = min(ends, key=lambda x: x[0]), max(ends, key=lambda x: x[0])
        length = hi[0] - lo[0]
        ts: list[float] = []
        offs: list[float] = []
        for p0, p1 in survey:
            d = p1 - p0
            seg = float(np.linalg.norm(d))
            if seg < 0.3 or abs(float(np.cross(u, d / seg))) > PARALLEL:
                continue
            perp = abs(float(((p0 + p1) / 2 - a) @ n))
            if perp > thick / 2 + 0.25:
                continue
            t0, t1 = sorted([float((p0 - a) @ u), float((p1 - a) @ u)])
            if min(t1, hi[0]) - max(t0, lo[0]) < 0.5 * (t1 - t0):
                continue
            ts += [t0, t1]
            offs.append(max(0.0, perp - thick / 2))
        if not ts:
            continue
        t0 = min(ts) - _joint(scene, lo[1], lo[2])
        t1 = max(ts) + _joint(scene, hi[1], hi[2])
        if abs(t0 - lo[0]) > 0.6 or abs(t1 - hi[0]) > 0.6:
            continue
        moves = [EndMove(wall_id=lo[1].id, end=lo[2], to=_pt(a + u * t0)),
                 EndMove(wall_id=hi[1].id, end=hi[2], to=_pt(a + u * t1))]  # fmt: skip
        more = f" (+{len(run) - 1} pieces)" if len(run) > 1 else ""
        out.append(Measurement(
            id=f"wall_length:{ref.id}", kind="wall_length", target_id=ref.id,
            label=f"Wall {ref.id}{more} length", plan=round(length, 3), measured=round(t1 - t0, 3),
            confidence=round(quality * math.exp(-float(np.median(offs)) / 0.15), 2),
            differs=abs(t1 - t0 - length) >= TOL,
            at=[_pt(a + u * lo[0]), _pt(a + u * hi[0])], moves=moves,
        ))  # fmt: skip
    return out


def measure_openings(
    scene: Scene, survey: list[dict], quality: float
) -> list[Measurement]:
    """Plan openings matched to survey ones of the same family (door or window) on the same wall
    line, nearest first, each used once: position, width, head height and, for windows, sill."""
    walls = {w.id: w for w in scene.walls}
    cands = []
    for o in scene.openings:
        w = walls[o.wall_id]
        a, u, n = _along(w)
        centre = o.offset + o.width / 2
        for j, v in enumerate(survey):
            if v["type"] != _family(o.type):
                continue
            p0, p1 = np.array(v["segment"][:2]), np.array(v["segment"][2:])
            perp = abs(float(((p0 + p1) / 2 - a) @ n))
            t0, t1 = sorted([float((p0 - a) @ u), float((p1 - a) @ u)])
            dc = abs((t0 + t1) / 2 - centre)
            if perp <= w.thickness / 2 + 0.3 and dc <= max(0.75, o.width):
                cands.append((dc + perp, o.id, j, t0, t1, perp))
    cands.sort(key=lambda c: c[0])
    by_id = {o.id: o for o in scene.openings}
    done, used, out = set[str](), set[int](), []
    for _, oid, j, t0, t1, perp in cands:
        if oid in done or j in used:
            continue
        done.add(oid)
        used.add(j)
        o, v = by_id[oid], survey[j]
        w = walls[o.wall_id]
        a, u, _ = _along(w)
        conf = quality * math.exp(-max(0.0, perp - w.thickness / 2) / 0.15)
        at = [_pt(a + u * t0), _pt(a + u * t1)]
        name = f"{o.type.capitalize()} {o.id}"
        out += [
            _measure("opening_offset", oid, f"{name} position (from wall {w.id} start)",
                     o.offset, t0, conf, at),
            _measure("opening_width", oid, f"{name} width", o.width, t1 - t0, conf, at),
            _measure("head_height", oid, f"{name} head height", o.sill + o.height,
                     v["sill"] + v["height"], conf, at),
        ]  # fmt: skip
        if _family(o.type) == "window":
            out.append(
                _measure(
                    "sill_height",
                    oid,
                    f"{name} sill height",
                    o.sill,
                    v["sill"],
                    conf,
                    at,
                )
            )
    return out


CEILING_RANGE = (
    2.0,
    5.0,
)  # metres: a floor-to-ceiling height outside this is a misread


def cloud_height(xyz: np.ndarray, cell: float = 0.3) -> tuple[float, float] | None:
    """Floor-to-ceiling height from the points above one room's floor: the densest 2 cm layer
    in the lower and in the upper half, each of which must be a plane across the room (cover a
    quarter of the 30 cm cells the room's points occupy), not a band of wall or railing. None
    if either is missing (a walkthrough often never looks up) or the height is implausible."""
    if len(xyz) < 300:
        return None
    z = xyz[:, 2]
    cells = {(int(x // cell), int(y // cell)) for x, y in xyz[:, :2]}
    lo, hi = np.percentile(z, [1, 99])
    split = (lo + hi) / 2
    levels = []
    for part in (xyz[z < split], xyz[z >= split]):
        if len(part) < 50:
            return None
        pz = part[:, 2]
        hist, edges = np.histogram(pz, np.arange(pz.min(), pz.max() + 0.02, 0.02))
        peak = (edges[hist.argmax()] + edges[hist.argmax() + 1]) / 2
        layer = part[np.abs(pz - peak) < 0.03]
        covered = {(int(x // cell), int(y // cell)) for x, y in layer[:, :2]}
        if len(layer) < 50 or len(covered) < 0.25 * len(cells):
            return None
        levels.append((float(np.median(layer[:, 2])), len(layer)))
    (floor, n_floor), (ceiling, n_ceiling) = levels
    if not CEILING_RANGE[0] <= ceiling - floor <= CEILING_RANGE[1]:
        return None
    return ceiling - floor, min(1.0, n_floor / 400) * min(1.0, n_ceiling / 400)


def measure_ceilings(
    r: ResolvedScene, cloud: np.ndarray | None, survey: np.ndarray, heights: list[float],
    quality: float,
) -> list[Measurement]:  # fmt: skip
    """Each room's ceiling height against the median height of its walls: from the point cloud
    over the room (25 cm in from its walls), else from the survey walls along its outline."""
    walls = {w.id: w for w in r.scene.walls}
    out = []
    for room in r.rooms:
        hs = [walls[i].height for i in room.wall_ids if i in walls]
        if room.polygon is None or not hs:
            continue
        poly = shapely.Polygon(room.polygon.exterior, room.polygon.holes)
        got = None
        if cloud is not None:
            inner = poly.buffer(-0.25)
            inside = shapely.contains_xy(inner, cloud[:, 0], cloud[:, 1])
            got = cloud_height(cloud[inside])
        if got is None and len(survey):
            mids = survey.mean(1)
            band = poly.buffer(0.4).difference(poly.buffer(-0.4))
            near = [
                h
                for h, ok in zip(
                    heights,
                    shapely.contains_xy(band, mids[:, 0], mids[:, 1]),
                    strict=True,
                )
                if ok
            ]
            if near:
                got = float(np.median(near)), 0.8 * min(1.0, len(near) / 3)
        if got is None:
            continue
        height, conf = got
        out.append(_measure("ceiling_height", room.id, f"{room.label} ceiling height",
                            float(np.median(hs)), height, quality * conf, list(room.polygon.exterior)))  # fmt: skip
    return out


def calibrate(
    base: Scene, base_version: int, layout: dict, source: Literal["video", "roomplan"],
    cloud: np.ndarray | None = None, cameras: list[tuple[float, float, float, str]] = (),  # type: ignore[assignment]
    start: np.ndarray | None = None, pairs: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[Calibration, np.ndarray | None]:  # fmt: skip
    """Register the survey to `base` and measure it. cloud: survey points (n, 3+); cameras:
    (x, y, t, frame file) in survey xy. Returns the calibration and the cloud on the plan. An
    unreliable fit is returned without measurements, for the user to correct."""
    params, fit = register_survey(
        base, layout, start, pairs, metric=source == "roomplan"
    )
    s = params[0]
    segs = survey_segments(layout)
    on_plan = np.stack([apply(params, seg) for seg in segs]) if len(segs) else segs
    plan_cloud = None
    if cloud is not None:
        plan_cloud = cloud.copy()
        plan_cloud[:, :2] = apply(params, cloud[:, :2])
        plan_cloud[:, 2] = s * cloud[:, 2]
    measurements: list[Measurement] = []
    if fit.reliable:
        q = fit.inlier_ratio
        heights = [s * float(w.get("height", 0.0)) for w in layout["walls"]]
        resolved = resolve(base, [])
        measurements = [
            *measure_walls(base, on_plan, q),
            *measure_openings(base, _video_openings(layout, params), q),
            *measure_ceilings(resolved, plan_cloud, on_plan, heights, q),
        ]
    cams = [
        CameraPoint(x=float(p[0]), y=float(p[1]), t=t, file=f)
        for (x, y, t, f) in cameras
        for p in [apply(params, np.array([[x, y]]))[0]]
    ]
    cal = Calibration(
        source=source, base_version=base_version, fit=fit,
        survey_walls=[(_pt(a), _pt(b)) for a, b in on_plan], measurements=measurements,
        cameras=cams,
    )  # fmt: skip
    return cal, plan_cloud


# Accepting -----------------------------------------------------------------------------------


def corrections(r: ResolvedScene, chosen: list[Measurement]) -> list[Op]:
    """Ops that make the scene match the chosen measurements: wall ends, then openings (one
    update per opening; positions follow a wall start that moved), then wall heights (a wall
    between rooms takes the tallest of their ceilings)."""
    walls = {w.id: w for w in r.scene.walls}
    openings = {o.id: o for o in r.scene.openings}
    rooms = {x.id: x for x in r.rooms}
    ops: list[Op] = []
    shift: dict[str, float] = {}
    ends: dict[str, dict[str, Point2]] = {}
    for m in chosen:
        for mv in m.moves:
            ends.setdefault(mv.wall_id, {})[mv.end] = mv.to
            if mv.end == "a":  # openings are placed from the wall's a end
                a, u, _ = _along(walls[mv.wall_id])
                shift[mv.wall_id] = float((np.array(mv.to) - a) @ u)
    ops += [MoveWall(wall_id=w, a=e.get("a"), b=e.get("b")) for w, e in ends.items()]
    fields: dict[str, dict[str, float]] = {}
    for m in chosen:
        if m.target_id in openings:
            fields.setdefault(m.target_id, {})[m.kind] = m.measured
    for oid, f in fields.items():
        o = openings[oid]
        change: dict[str, float] = {}
        if "opening_offset" in f:
            change["offset"] = max(0.0, f["opening_offset"] - shift.get(o.wall_id, 0.0))
        if "opening_width" in f:
            change["width"] = f["opening_width"]
        if "sill_height" in f:
            change["sill"] = f["sill_height"]
        if "head_height" in f:
            change["height"] = f["head_height"] - change.get("sill", o.sill)
        ops.append(UpdateOpening(opening_id=oid, **change))  # pyright: ignore[reportArgumentType]
    heights: dict[str, float] = {}
    for m in chosen:
        if m.kind == "ceiling_height":
            for wid in rooms[m.target_id].wall_ids:
                heights[wid] = max(heights.get(wid, 0.0), m.measured)
    corrected = {m.target_id for m in chosen if m.kind == "ceiling_height"}
    for (
        room
    ) in r.rooms:  # a wall shared with a room that keeps its ceiling keeps its height
        if room.id not in corrected:
            for wid in set(room.wall_ids) & heights.keys():
                heights[wid] = max(heights[wid], walls[wid].height)
    heights = {w: h for w, h in heights.items() if abs(h - walls[w].height) > 1e-6}
    ops += [SetWallHeight(wall_id=w, height=h) for w, h in heights.items()]
    return ops


class KeptVariant(Model):
    variant_id: str
    name: str
    error: str


class Accepted(Model):
    version: int = Field(description="The new base version.")
    ops: list[Op]
    rebased: list[str] = Field(description="Variants moved onto the new base.")
    kept: list[KeptVariant] = Field(
        description="Variants whose ops no longer apply: left on the old base for review."
    )


class StaleCalibration(ValueError):
    pass


def load(project_id: str) -> Calibration:
    path = project_dir(project_id) / FILE
    if not path.is_file():
        raise FileNotFoundError("no calibration yet: run the calibrate stage")
    return Calibration.model_validate_json(path.read_text())


def accept(project_id: str, ids: list[str]) -> Accepted:
    """Write the chosen measurements as a new base (bases/<n>.json, its ops and source in
    bases/<n>.corrections.json) and rebase the old base's variants onto it. A variant whose ops
    fail on the new base keeps its old base and is reported, never edited."""
    cal = load(project_id)
    latest = max(variant_store.base_versions(project_id), default=0)
    if cal.base_version != latest:
        raise StaleCalibration(
            f"the calibration measured base {cal.base_version}, the latest is {latest}: run it again"
        )
    by_id = {m.id: m for m in cal.measurements}
    unknown = sorted(set(ids) - by_id.keys())
    if unknown or not ids:
        raise ValueError(
            f"unknown measurements: {unknown}" if unknown else "nothing to accept"
        )
    base = variant_store.load_base(project_id, cal.base_version)
    ops = corrections(resolve(base, []), [by_id[i] for i in ids])
    new = replay(base, ops)  # OpError: the corrections themselves conflict
    version = variant_store.save_base(project_id, new)
    record = {
        "parent": cal.base_version, "source": cal.source, "measurements": ids,
        "ops": [OP.dump_python(op, mode="json") for op in ops],
    }  # fmt: skip
    root = project_dir(project_id)
    (root / "bases" / f"{version}.corrections.json").write_text(
        json.dumps(record, indent=1)
    )
    rebased, kept = [], []
    for v in variant_store.list_variants(project_id):
        if v.base_version != cal.base_version:
            continue
        try:
            replay(new, v.ops)
        except OpError as e:
            kept.append(KeptVariant(variant_id=v.id, name=v.name, error=str(e)))
            continue
        variant_store.rebase(project_id, v.id, version)
        rebased.append(v.id)
    return Accepted(version=version, ops=ops, rebased=rebased, kept=kept)


def save(project_id: str, cal: Calibration) -> Path:
    path = project_dir(project_id) / FILE
    path.parent.mkdir(exist_ok=True)
    path.write_text(cal.model_dump_json(indent=1))
    return path
