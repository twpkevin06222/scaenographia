"""Deterministic resolvers: a region tool call -> ops. They decide WHERE (coordinates, walls,
anchors); the LLM only chose WHAT. When more than one result is reasonable they return all of
them as candidates for the user to pick from; they never guess silently."""

import itertools
import math
import uuid
from pathlib import Path
from typing import Any, Literal

from shapely import LineString, Point, Polygon
from shapely.geometry.base import BaseGeometry

from scaenographia.design.ops import (
    AddOpening,
    AddRoom,
    AddWall,
    Op,
    PlaceObject,
    RemoveWall,
    SetRoomType,
    SwapObjectDesign,
)
from scaenographia.geometry.walls import from_shape
from scaenographia.objects.catalog import CatalogItem, categories, find_category
from scaenographia.prompting.client import ToolCall, call_tools, user_message
from scaenographia.prompting.context import house_summary, region_context
from scaenographia.prompting.region import (
    Region,
    SpatialPrompt,
    selection_region,
    surface_target,
)
from scaenographia.prompting.tools import (
    SYSTEM,
    TOOLS,
    AddOpeningInRegion,
    AddPartition,
    ApplyStyle,
    FurnishZone,
    GenerateBuiltIn,
    LightGrid,
    LightsOver,
    LightStrip,
    PlaceLight,
    PlaceObjectInRegion,
    Position,
    SetMaterial,
    SetRoomTypeInRegion,
)
from scaenographia.prompting.tools import SwapObjectDesign as SwapTool
from scaenographia.scene.models import (
    Dims,
    Model,
    Opening,
    OpeningType,
    Point2,
    Room,
    RoomAnchor,
    SceneObject,
    Wall,
    WallAnchor,
    WallKind,
)
from scaenographia.scene.resolved import DerivedRoom, ResolvedScene

ANGLE_SNAP = 7.0  # degrees: lines this close to 0/90 become exactly 0/90
EXTEND = 0.6  # metres: partition ends reach walls this close (T-junctions)
SQUARE = (
    0.15  # a box whose sides differ by less than this share is square: two candidates
)
CLEARANCE = 0.05  # metres between a fitted object and the region's edge
WALL_REACH = 0.6  # metres: a region this close to a wall can put an object against it
TIE = 0.15  # metres: walls this close in distance are equally good candidates
STUB = 0.5  # a wall the region runs along for less than this share of the best one is a stub
JAMB = 0.25  # metres from a partition's ends to an opening in it
TOUCH = 0.05  # metres beyond a wall's face that still counts as touching it
MIN_SEGMENT = 0.05  # metres

WALL_DEFAULTS: dict[WallKind, tuple[float, float]] = {  # thickness, height
    "exterior": (0.25, 2.7),
    "structural": (0.2, 2.7),
    "partition": (0.1, 2.7),
    "half_wall": (0.1, 1.1),
    "glass": (0.05, 2.7),
    "boundary": (0.02, 2.7),
}
OPENING_DEFAULTS: dict[
    OpeningType, tuple[float, float, float]
] = {  # width, height, sill
    "door": (0.9, 2.1, 0.0),
    "sliding": (1.8, 2.1, 0.0),
    "pocket": (0.8, 2.1, 0.0),
    "window": (1.2, 1.2, 0.9),
    "archway": (1.2, 2.1, 0.0),
}
DIRECTIONS: dict[str, Point2] = {
    "top": (0, -1),
    "bottom": (0, 1),
    "left": (-1, 0),
    "right": (1, 0),
}


class ResolveError(ValueError):
    """The call cannot be carried out in this region; the message says why."""


class Candidate(Model):
    label: str
    ops: list[Op]
    confirm: str | None = None  # the user must confirm this first (structural removals)


class CallPlan(Model):
    tool: str
    args: dict[str, Any]
    candidates: list[Candidate]
    error: str | None = None


class RegionPlan(Model):
    region: Region
    calls: list[CallPlan]


def _id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:8]}"


def _unit(a: Point2, b: Point2) -> Point2:
    d = math.dist(a, b)
    return ((b[0] - a[0]) / d, (b[1] - a[1]) / d)


def _cross(u: Point2, v: Point2) -> float:
    return u[0] * v[1] - u[1] * v[0]


def _dot(u: Point2, v: Point2) -> float:
    return u[0] * v[0] + u[1] * v[1]


def _coords(g: BaseGeometry) -> list[Point2]:
    if isinstance(g, Polygon):
        return [(x, y) for x, y in g.exterior.coords]
    return [(x, y) for x, y in g.coords]  # type: ignore[attr-defined]


# Partitions ------------------------------------------------------------------------------


def snap_angles(points: list[Point2]) -> list[Point2]:
    """Each segment within ANGLE_SNAP of 0/90 degrees is turned onto the axis, keeping its
    length; later points move with it."""
    out = [points[0]]
    for p, q in itertools.pairwise(points):
        dx, dy = q[0] - p[0], q[1] - p[1]
        length = math.hypot(dx, dy)
        angle = math.degrees(math.atan2(dy, dx))
        axis = round(angle / 90) * 90
        if abs(angle - axis) <= ANGLE_SNAP:
            angle = axis
        r = math.radians(angle)
        last = out[-1]
        out.append((last[0] + length * math.cos(r), last[1] + length * math.sin(r)))
    return out


def _reach(p: Point2, u: Point2, walls: list[Wall]) -> tuple[Point2, Wall | None]:
    """p moved along u (either way, at most EXTEND) onto the nearest wall it can meet."""
    best: tuple[float, Wall] | None = None
    for w in walls:
        e = (w.b[0] - w.a[0], w.b[1] - w.a[1])
        den = _cross(u, e)
        if abs(den) < 1e-9:
            continue
        ap = (w.a[0] - p[0], w.a[1] - p[1])
        s, t = _cross(ap, e) / den, _cross(ap, u) / den
        if (
            -1e-6 <= t <= 1 + 1e-6
            and abs(s) <= EXTEND
            and (best is None or abs(s) < abs(best[0]))
        ):
            best = (s, w)
    if best is None:
        return p, None
    s, w = best
    return (p[0] + u[0] * s, p[1] + u[1] * s), w


def partition_line(
    points: list[Point2], walls: list[Wall]
) -> tuple[list[Point2], list[Wall]]:
    """Snap a drawn polyline to 0/90 degrees and extend (or trim) its two ends onto walls."""
    pts = snap_angles(points)
    start, w0 = _reach(pts[0], _unit(pts[1], pts[0]), walls)
    end, w1 = _reach(pts[-1], _unit(pts[-2], pts[-1]), walls)
    pts = [start, *pts[1:-1], end]
    return pts, [w for w in (w0, w1) if w is not None]


def _box_axes(g: BaseGeometry) -> list[tuple[str, list[Point2]]]:
    """The centre line(s) along a box's long side; both for a square box."""
    rect = g.minimum_rotated_rectangle
    c = _coords(rect)[:4]
    mids = [
        ((c[i][0] + c[(i + 1) % 4][0]) / 2, (c[i][1] + c[(i + 1) % 4][1]) / 2)
        for i in range(4)
    ]
    side = [math.dist(c[i], c[(i + 1) % 4]) for i in range(2)]
    # mids[1]-mids[3] runs parallel to side 0; mids[0]-mids[2] parallel to side 1.
    lines = [(side[0], [mids[3], mids[1]]), (side[1], [mids[0], mids[2]])]
    lines.sort(key=lambda x: -x[0])
    if (lines[0][0] - lines[1][0]) / lines[0][0] > SQUARE:
        lines = lines[:1]
    out = []
    for _, (a, b) in lines:
        if abs(a[0] - b[0]) >= abs(a[1] - b[1]):
            a, b = sorted((a, b))
            out.append(("running left to right", [a, b]))
        else:
            a, b = sorted((a, b), key=lambda p: p[1])
            out.append(("running top to bottom", [a, b]))
    return out


def _opening_offset(
    length: float, width: float, position: Position, lo: float, hi: float
) -> float:
    """Where an opening of `width` starts along [lo, hi] of a wall of `length`."""
    if position == "start":
        off = lo
    elif position == "end":
        off = hi - width
    else:
        off = (lo + hi) / 2 - width / 2
    return round(min(max(off, 0.0), length - width), 3)


def _opening(
    wall: Wall, type_: OpeningType, width: float | None, offset: float
) -> Opening:
    w0, h0, sill = OPENING_DEFAULTS[type_]
    height = min(h0, wall.height - sill)
    if height <= 0:
        raise ResolveError(f"wall {wall.id} is too low for a {type_}")
    return Opening(
        id=_id("o"), wall_id=wall.id, type=type_, offset=offset, width=width or w0, height=height,
        sill=sill,
    )  # fmt: skip


def add_partition(
    args: AddPartition, r: ResolvedScene, region: Region
) -> list[Candidate]:
    g = region.geometry()
    if isinstance(g, Point):
        raise ResolveError("draw a line or a box for a partition")
    drawn = (
        [("along the line", region.points)] if region.kind == "line" else _box_axes(g)
    )
    out = []
    for label, points in drawn:
        pts, joined = partition_line(points, r.scene.walls)
        thickness, height = WALL_DEFAULTS[args.kind]
        if joined and args.kind not in ("half_wall", "boundary"):
            height = max(w.height for w in joined)
        walls = [
            Wall(
                id=_id("w"),
                a=a,
                b=b,
                thickness=args.thickness or thickness,
                height=height,
                kind=args.kind,
            )
            for a, b in itertools.pairwise(pts)
            if math.dist(a, b) >= MIN_SEGMENT
        ]
        if not walls:
            raise ResolveError("the drawn line is too short for a wall")
        ops: list[Op] = [AddWall(wall=w) for w in walls]
        if (o := args.opening) is not None:
            host = max(walls, key=lambda w: w.length)
            width = o.width or OPENING_DEFAULTS[o.type][0]
            if width > host.length - 2 * JAMB:
                raise ResolveError(
                    f"a {width:.2f} m {o.type} does not fit in a {host.length:.2f} m wall"
                )
            off = _opening_offset(
                host.length, width, o.position, JAMB, host.length - JAMB
            )
            ops.append(AddOpening(opening=_opening(host, o.type, width, off)))
        ends = "between walls" if len(joined) == 2 else f"meeting {len(joined)} wall(s)"
        length = sum(w.length for w in walls)
        out.append(
            Candidate(label=f"{args.kind} {length:.2f} m, {label}, {ends}", ops=ops)
        )
    return out


# Removal ---------------------------------------------------------------------------------


def remove_walls(
    r: ResolvedScene, region: Region, selected: list[str]
) -> list[Candidate]:
    g = region.geometry()
    walls = r.scene.walls
    picked = [w for w in walls if w.id in selected]
    if not picked and isinstance(g, Point):
        near = min(
            walls, key=lambda w: LineString([w.a, w.b]).distance(g), default=None
        )
        if near and LineString([near.a, near.b]).distance(g) <= max(
            0.3, near.thickness
        ):
            picked = [near]
    elif not picked and isinstance(g, LineString):
        ends = [Point(region.points[0]), Point(region.points[-1])]
        for w in walls:
            line = LineString([w.a, w.b])
            traced = line.intersection(g.buffer(0.1)).length >= 0.5 * w.length
            hit = line.intersection(g)
            crossed = not hit.is_empty and all(hit.distance(e) > 0.05 for e in ends)
            if traced or crossed:
                picked.append(w)
    elif not picked:
        picked = [
            w
            for w in walls
            if LineString([w.a, w.b]).intersection(g).length >= 0.5 * w.length
        ]
    if not picked:
        raise ResolveError("no walls in the region")
    heavy = [w for w in picked if w.kind in ("structural", "exterior")]
    confirm = (
        f"This removes {', '.join(f'{w.kind} wall {w.id}' for w in heavy)}. "
        "Structural and exterior walls need an engineer's check. Remove them?"
        if heavy
        else None
    )
    ids = ", ".join(w.id for w in picked)
    return [
        Candidate(
            label=f"remove {ids}",
            ops=[RemoveWall(wall_id=w.id) for w in picked],
            confirm=confirm,
        )
    ]


# Openings --------------------------------------------------------------------------------


def add_opening(
    args: AddOpeningInRegion, r: ResolvedScene, region: Region
) -> list[Candidate]:
    g = region.geometry()
    width = args.width or OPENING_DEFAULTS[args.type][0]
    touched: list[tuple[float, Wall, float, float]] = []  # overlap, wall, t0, t1
    for w in r.scene.walls:
        if w.kind == "boundary":
            continue
        line = LineString([w.a, w.b])
        reach = w.thickness / 2 + TOUCH
        if line.distance(g) > reach or w.length < width:
            continue
        # The stretch of wall the region covers: its outline projected onto the wall.
        u = _unit(w.a, w.b)
        ts = [_dot((x - w.a[0], y - w.a[1]), u) for x, y in _coords(g)]
        t0, t1 = max(min(ts), 0.0), min(max(ts), w.length)
        if t0 > t1:
            continue
        touched.append((t1 - t0, w, t0, t1))
    if not touched:
        raise ResolveError(
            f"the region touches no wall long enough for a {width:.2f} m {args.type}"
        )
    touched.sort(key=lambda x: -x[0])
    out = []
    for _, w, t0, t1 in touched:
        off = _opening_offset(w.length, width, args.position, t0, t1)
        if t1 - t0 < width:  # a point or a short stroke: centre on it
            off = _opening_offset(w.length, width, "centre", t0, t1)
        opening = _opening(w, args.type, width, off)
        label = f"{args.type} {width:.2f} m in {w.kind} wall {w.id}, {off:.2f} m from its start"
        out.append(Candidate(label=label, ops=[AddOpening(opening=opening)]))
    return out


# Rooms -----------------------------------------------------------------------------------


def _area(g: BaseGeometry) -> BaseGeometry:
    return g if g.area > 0 else g.buffer(0.05)


def set_room_type(
    args: SetRoomTypeInRegion, r: ResolvedScene, region: Region
) -> list[Candidate]:
    area = _area(region.geometry())
    hits = []
    for room in r.rooms:
        if room.polygon is None:
            continue
        overlap = from_shape(room.polygon).intersection(area)
        if overlap.area > 0:
            hits.append((overlap.area, room, overlap))
    if not hits:
        raise ResolveError("the region is in no room")
    top = max(a for a, _, _ in hits)
    out = []
    for share, room, overlap in sorted(hits, key=lambda x: -x[0]):
        if share < 0.25 * top:
            continue
        if room.auto:
            p = overlap.representative_point()
            new = Room(
                id=_id("room"), label=args.type.title(), type=args.type, seed=(p.x, p.y)
            )
            out.append(
                Candidate(
                    label=f"unlabelled room -> {args.type}", ops=[AddRoom(room=new)]
                )
            )
        else:
            out.append(
                Candidate(
                    label=f"{room.label} -> {args.type}",
                    ops=[SetRoomType(room_id=room.id, type=args.type)],
                )
            )
    return out


# Objects ---------------------------------------------------------------------------------


def _room_at(r: ResolvedScene, p: Point) -> DerivedRoom:
    for room in r.rooms:
        if room.polygon is not None and from_shape(room.polygon).contains(p):
            if room.auto:
                raise ResolveError(
                    "label this room first (room tool), then place objects in it"
                )
            return room
    raise ResolveError("the region is not inside a room")


def _fit(
    fit: str, size: tuple[float, float], along: float, depth: float
) -> tuple[float, float]:
    w0, d0 = size
    if fit == "exact":
        return w0, d0
    if fit == "fill":
        if not (0 < along < math.inf and 0 < depth < math.inf):
            raise ResolveError("draw a box or lasso for the object to fill")
        return round(along, 3), round(depth, 3)
    k = min(1.0, along / w0, depth / d0)
    if k <= 0:
        raise ResolveError("the region is too small for it")
    return round(w0 * k, 3), round(d0 * k, 3)


def _extent(points: list[Point2], axis: Point2) -> tuple[float, float]:
    ts = [_dot(p, axis) for p in points]
    return min(ts), max(ts)


def _source(args: PlaceObjectInRegion) -> Literal["reference", "prompt"]:
    return "reference" if args.reference_object_id else "prompt"


def _against_wall(
    args: PlaceObjectInRegion, r: ResolvedScene, g: BaseGeometry, room: DerivedRoom, size: tuple[float, float],
    h: float, category: str, asset_id: str | None,
) -> list[Candidate]:  # fmt: skip
    c = g.centroid
    options = []
    for w in r.scene.walls:
        d = LineString([w.a, w.b]).distance(g) - w.thickness / 2
        if d > WALL_REACH:
            continue
        if args.against_wall not in (None, "nearest"):
            foot = LineString([w.a, w.b]).interpolate(LineString([w.a, w.b]).project(c))
            dx, dy = foot.x - c.x, foot.y - c.y
            side = (
                ("right" if dx > 0 else "left")
                if abs(dx) >= abs(dy)
                else ("bottom" if dy > 0 else "top")
            )
            if side != args.against_wall:
                continue
        options.append((max(d, 0.0), w))
    if not options:
        raise ResolveError("no wall close enough to the region to put it against")
    options.sort(key=lambda x: x[0])
    out: list[tuple[float, Candidate]] = []
    error = ResolveError("the region does not run along a wall")
    for d, w in options:
        if d - options[0][0] > TIE:
            break
        u = _unit(w.a, w.b)
        left = (-u[1], u[0])
        rel = [(p[0] - w.a[0], p[1] - w.a[1]) for p in _coords(g)]
        side = "left" if _dot((c.x - w.a[0], c.y - w.a[1]), left) > 0 else "right"
        n = left if side == "left" else (-left[0], -left[1])
        t0, t1 = _extent(rel, u)
        t0, t1 = max(t0, 0.0), min(t1, w.length)
        if t1 < t0:  # the region lies past this wall's ends
            continue
        if isinstance(g, Point):
            along = depth = math.inf
        else:
            along = t1 - t0 - 2 * CLEARANCE
            depth = _extent(rel, n)[1] - w.thickness / 2 - CLEARANCE
        # A vectorized wall is often many short pieces: one that can't take the object must
        # not hide the pieces that can.
        try:
            dims = _fit(args.fit, size, along, depth)
        except ResolveError as e:
            error = e
            continue
        anchor = WallAnchor(
            room_id=room.id, wall_id=w.id, side=side, offset_m=round((t0 + t1) / 2, 3)
        )
        obj = SceneObject(id=_id("obj"), category=category, asset_id=asset_id, anchor=anchor,
                          dims=Dims(w=dims[0], d=dims[1], h=h), source=_source(args))  # fmt: skip
        out.append(
            (
                t1 - t0,
                Candidate(
                    label=f"{category} against {w.kind} wall {w.id}",
                    ops=[PlaceObject(object=obj)],
                ),
            )
        )
    if not out:
        raise error
    out.sort(key=lambda x: -x[0])  # the wall the region runs along furthest first
    return [cand for run, cand in out if run >= STUB * out[0][0]]


def _front(
    args: PlaceObjectInRegion, r: ResolvedScene, room: DerivedRoom, c: Point
) -> Point2:
    facing = args.facing or "room_centre"
    if facing in DIRECTIONS:
        return DIRECTIONS[facing]
    if facing == "room_centre":
        rc = from_shape(room.polygon).centroid  # type: ignore[arg-type]
        target = (rc.x, rc.y)
    else:
        poly = from_shape(room.polygon).buffer(0.3)  # type: ignore[arg-type]
        types = {o.id: o.type for o in r.scene.openings}
        mids = [
            ((og.a[0] + og.b[0]) / 2, (og.a[1] + og.b[1]) / 2)
            for og in r.openings
            if (types.get(og.opening_id) == "window") == (facing == "window")
        ]
        mids = [m for m in mids if poly.contains(Point(m))]
        if not mids:
            raise ResolveError(f"this room has no {facing} to face")
        target = min(mids, key=lambda m: math.dist(m, (c.x, c.y)))
    if math.dist(target, (c.x, c.y)) < 1e-6:
        return DIRECTIONS["bottom"]
    return _unit((c.x, c.y), target)


def reference_objects(
    catalog: dict[str, CatalogItem], reference_image_ids: list[str]
) -> dict[str, CatalogItem]:
    """Catalogue objects made from these reference images (in the reference viewer)."""
    return {
        k: v
        for k, v in catalog.items()
        if v.provenance
        and v.provenance.reference_image
        and v.provenance.reference_image.rsplit("/", 1)[-1] in reference_image_ids
    }


def _catalog_item(
    args: PlaceObjectInRegion, catalog: dict[str, CatalogItem]
) -> tuple[str | None, str, CatalogItem]:
    """(asset id, category, entry) for a reference object or a category."""
    ref = args.reference_object_id
    if ref is not None:
        # the LLM may name the object, or the reference image it was made from
        hits = (
            {ref: catalog[ref]} if ref in catalog else reference_objects(catalog, [ref])
        )
        if not hits:
            raise ResolveError(
                "no object has been made from that reference image yet: cut it out in "
                "the reference viewer first"
            )
        asset_id, item = next(iter(hits.items()))
        return asset_id, item.category or asset_id, item
    if args.category is None:
        raise ResolveError("name a category or attach a reference object")
    found = find_category(catalog, args.category)
    if found is None:
        raise ResolveError(
            f"unknown category {args.category!r}; known: {', '.join(categories(catalog))}"
        )
    asset_id, item = found
    return (asset_id if asset_id != args.category else None), args.category, item


def place_object(
    args: PlaceObjectInRegion,
    r: ResolvedScene,
    region: Region,
    catalog: dict[str, CatalogItem],
) -> list[Candidate]:
    asset_id, category, item = _catalog_item(args, catalog)
    g = region.geometry()
    if isinstance(g, LineString):
        raise ResolveError("draw a box, lasso or point to place an object")
    room = _room_at(r, g.centroid)
    size = (item.size[0], item.size[1])
    if args.against_wall is not None:
        return _against_wall(args, r, g, room, size, item.size[2], category, asset_id)

    c = g.centroid
    f = _front(args, r, room, c)
    # Square the front with the region's sides (the axes for a point), so the footprint lines up.
    if isinstance(g, Polygon):
        corners = _coords(g.minimum_rotated_rectangle)
        e = _unit(corners[0], corners[1])
    else:
        e = (1.0, 0.0)
    axes = [e, (-e[1], e[0]), (-e[0], -e[1]), (e[1], -e[0])]
    f = max(axes, key=lambda a: _dot(a, f))
    x = (f[1], -f[0])  # the object's width axis (local +x)
    pts = _coords(g)
    if isinstance(g, Point):
        along = depth = math.inf
        centre = (c.x, c.y)
    else:
        x0, x1 = _extent(pts, x)
        f0, f1 = _extent(pts, f)
        along, depth = x1 - x0 - 2 * CLEARANCE, f1 - f0 - 2 * CLEARANCE
        mx, mf = (x0 + x1) / 2, (f0 + f1) / 2
        centre = (mx * x[0] + mf * f[0], mx * x[1] + mf * f[1])
    w, d = _fit(args.fit, size, along, depth)
    bounds = from_shape(room.polygon).bounds  # type: ignore[arg-type]
    u = (centre[0] - bounds[0]) / (bounds[2] - bounds[0])
    v = (centre[1] - bounds[1]) / (bounds[3] - bounds[1])
    yaw = math.degrees(math.atan2(-f[0], f[1])) % 360
    anchor = RoomAnchor(
        room_id=room.id, u=round(u, 4), v=round(v, 4), yaw=round(yaw, 2)
    )
    obj = SceneObject(id=_id("obj"), category=category, asset_id=asset_id, anchor=anchor,
                      dims=Dims(w=w, d=d, h=item.size[2]), source=_source(args))  # fmt: skip
    return [
        Candidate(
            label=f"{category} {w:.2f} x {d:.2f} m in {room.label}",
            ops=[PlaceObject(object=obj)],
        )
    ]


# Dispatch --------------------------------------------------------------------------------


def swap_object_design(
    args: SwapTool,
    r: ResolvedScene,
    catalog: dict[str, CatalogItem],
    selected: list[str],
) -> list[Candidate]:
    """The selected objects (and, for "same_in_room", every object of their category in their
    rooms) get the reference object's asset: same anchor, same footprint, its height."""
    asset_id, category, item = _catalog_item(
        PlaceObjectInRegion(reference_object_id=args.reference_object_id, fit="exact"),
        catalog,
    )
    objects = {o.id: o for o in r.scene.objects}
    picked = [
        objects[i]
        for i in dict.fromkeys(surface_target(k) for k in selected)
        if i in objects
    ]
    if not picked:
        raise ResolveError(
            "select the furniture to change first (click it in 2D or 3D)"
        )
    if args.which == "same_in_room":
        kinds = {(o.category, o.anchor.room_id) for o in picked}
        picked = [o for o in r.scene.objects if (o.category, o.anchor.room_id) in kinds]
    ops: list[Op] = [
        SwapObjectDesign(
            object_id=o.id,
            asset_id=asset_id or category,
            category=category,
            h=item.size[2],
        )
        for o in picked
    ]
    what = picked[0].category.replace("_", " ")
    label = (
        f"{len(ops)} {what}{'s' if len(ops) > 1 else ''} -> {asset_id}, same footprint"
    )
    return [Candidate(label=label, ops=ops)]


def resolve_call(
    call: ToolCall,
    r: ResolvedScene,
    region: Region,
    catalog: dict[str, CatalogItem],
    selected: list[str],
) -> list[Candidate]:
    a = call.args
    if isinstance(a, PlaceObjectInRegion):
        return place_object(a, r, region, catalog)
    if isinstance(a, AddPartition):
        return add_partition(a, r, region)
    if isinstance(a, AddOpeningInRegion):
        return add_opening(a, r, region)
    if isinstance(a, SetRoomTypeInRegion):
        return set_room_type(a, r, region)
    if call.name == "remove_walls_in_region":
        return remove_walls(r, region, selected)
    if isinstance(a, SwapTool):
        return swap_object_design(a, r, catalog, selected)
    if isinstance(a, SetMaterial | ApplyStyle):
        from scaenographia.styling import (
            prompting,
        )  # it builds on this module's Candidate

        if isinstance(a, SetMaterial):
            return prompting.set_material(a, r, region, selected)
        return prompting.apply_style(a, r, region, selected)
    if isinstance(a, LightGrid | LightsOver | LightStrip | PlaceLight):
        from scaenographia.styling import light_prompting as lp

        if isinstance(a, LightGrid):
            return lp.light_grid(a, r, region)
        if isinstance(a, LightsOver):
            return lp.lights_over(a, r, region, selected)
        if isinstance(a, LightStrip):
            return lp.light_strip(a, r, region, selected)
        return lp.place_light(a, r, region)
    from scaenographia.fixtures import (
        prompting as fp,
    )  # it builds on this module's Candidate

    if isinstance(a, FurnishZone):
        return fp.furnish_zone(a, r, region, catalog)
    if isinstance(a, GenerateBuiltIn):
        return fp.generate_builtin(a, r, region)
    raise ResolveError(f"no resolver for {call.name}")


def plan_prompt(
    prompt: SpatialPrompt, r: ResolvedScene, catalog: dict[str, CatalogItem], images: list[Path],
    client: Any = None,
) -> RegionPlan:  # fmt: skip
    """Ask the local VLM what to do in the region, then resolve each call against the current
    scene. Calls are resolved independently; their ops apply in order."""
    region = prompt.region or selection_region(r, prompt.selected_ids)
    g = region.geometry()
    refs = reference_objects(catalog, prompt.reference_image_ids)
    made = "".join(
        f"\n- {k}: {v.category or k}, {v.size[0]:.2f} x {v.size[1]:.2f} x {v.size[2]:.2f} m"
        for k, v in refs.items()
    )
    context = region_context(r, g, prompt.selected_ids)
    if made:
        context += (
            f"\nObjects made from the attached images (use reference_object_id):{made}"
        )
    messages = [
        {
            "role": "system",
            "content": SYSTEM.format(
                categories=", ".join(categories(catalog)), house=house_summary(r)
            ),
        },
        user_message(f"{prompt.text}\n\n{context}", list(images)),
    ]
    plans = []
    for call in call_tools(messages, TOOLS, client):
        args = call.args.model_dump(mode="json")
        try:
            candidates = resolve_call(call, r, region, catalog, prompt.selected_ids)
            plans.append(CallPlan(tool=call.name, args=args, candidates=candidates))
        except ResolveError as e:
            plans.append(
                CallPlan(tool=call.name, args=args, candidates=[], error=str(e))
            )
    return RegionPlan(region=region, calls=plans)
