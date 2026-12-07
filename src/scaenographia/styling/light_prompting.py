"""Resolvers for the lighting tools: the region and the furniture in it say where lights go;
the model only says what kind, how many, how warm and how bright."""

import math
import uuid

from shapely import LineString, Point, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from scaenographia.design.anchors import footprint
from scaenographia.design.ops import AddLight, Op
from scaenographia.geometry.walls import from_shape
from scaenographia.prompting.region import Region, surface_target
from scaenographia.prompting.resolvers import Candidate, ResolveError
from scaenographia.prompting.tools import LightGrid, LightsOver, LightStrip, PlaceLight
from scaenographia.scene.models import Light, RoomAnchor, SceneObject, Wall, WallAnchor
from scaenographia.scene.resolved import DerivedRoom, ResolvedScene

WALL_CLEARANCE = 0.4  # grid lights keep this far from wall centrelines
WALL_REACH = 1.0  # a strip or wall light goes on a wall this close to the region
PENDANT_DROP_ABOVE = 0.75
STRIP_SETBACK = 0.25  # strip under a 0.3 m deep cabinet, near its front
STRIP_HEIGHT = 1.45


def _id() -> str:
    return f"light-{uuid.uuid4().hex[:8]}"


def grid_points(area: Polygon, spacing: float) -> list[tuple[float, float]]:
    """Points `spacing` apart on a grid aligned with the area's minimum rotated rectangle and
    centred in it: round(side / spacing) per side, at least one."""
    rect = area.minimum_rotated_rectangle
    if not isinstance(rect, Polygon):  # a point or a line: one light in the middle
        c = area.centroid
        return [(c.x, c.y)]
    (x0, y0), (x1, y1), (x2, y2) = list(rect.exterior.coords)[:3]
    lu, lv = math.dist((x0, y0), (x1, y1)), math.dist((x1, y1), (x2, y2))
    u = ((x1 - x0) / lu, (y1 - y0) / lu) if lu else (1.0, 0.0)
    v = ((x2 - x1) / lv, (y2 - y1) / lv) if lv else (0.0, 1.0)
    c = rect.centroid
    nu, nv = max(1, round(lu / spacing)), max(1, round(lv / spacing))
    pts = []
    for i in range(nu):
        for j in range(nv):
            a, b = (i - (nu - 1) / 2) * spacing, (j - (nv - 1) / 2) * spacing
            pts.append(
                (
                    round(c.x + a * u[0] + b * v[0], 6),
                    round(c.y + a * u[1] + b * v[1], 6),
                )
            )
    return sorted(pts)


def _rooms(r: ResolvedScene) -> list[tuple[DerivedRoom, Polygon]]:
    return [
        (x, from_shape(x.polygon))
        for x in r.rooms
        if x.polygon is not None and not x.auto
    ]


def room_anchor(room: DerivedRoom, x: float, y: float) -> RoomAnchor:
    """The inverse of anchors.room_pose: fractions of the room's bounding box."""
    xs = [p[0] for p in room.polygon.exterior] if room.polygon else [x]
    ys = [p[1] for p in room.polygon.exterior] if room.polygon else [y]
    w, h = max(xs) - min(xs) or 1.0, max(ys) - min(ys) or 1.0
    return RoomAnchor(
        room_id=room.id, u=round((x - min(xs)) / w, 7), v=round((y - min(ys)) / h, 7)
    )


def _room_of(r: ResolvedScene, x: float, y: float) -> DerivedRoom:
    for room, poly in _rooms(r):
        if poly.contains(Point(x, y)):
            return room
    raise ResolveError("that is not inside a labelled room: label the room first")


def _area(r: ResolvedScene, region: Region) -> BaseGeometry:
    """The region, or for a point or line the rooms it touches."""
    g = region.geometry()
    if g.area > 1e-6:
        return g
    touched = [poly for _, poly in _rooms(r) if poly.intersects(g.buffer(0.05))]
    if not touched:
        raise ResolveError("the region is not in a labelled room")
    return unary_union(touched)


def _light(kind: str, anchor: RoomAnchor | WallAnchor, **kw: object) -> Light:
    return Light.model_validate(
        {"id": _id(), "kind": kind, "anchor": anchor.model_dump(), **kw}
    )


def light_grid(args: LightGrid, r: ResolvedScene, region: Region) -> list[Candidate]:
    area = _area(r, region)
    inside = [(room, poly.buffer(-WALL_CLEARANCE)) for room, poly in _rooms(r)]
    base = unary_union([area.intersection(poly) for _, poly in _rooms(r)])
    if base.is_empty or base.area < 1e-6:
        raise ResolveError("the region is not in a labelled room")
    ops: list[Op] = []
    for x, y in grid_points(base, args.spacing_m):  # type: ignore[arg-type]
        room = next((room for room, ok in inside if ok.contains(Point(x, y))), None)
        if room is None:
            continue  # too close to a wall, or in no room
        ops.append(AddLight(light=_light(args.kind, room_anchor(room, x, y), colour_temp_k=args.colour_temp_k,
                                         lumens=args.lumens, beam_deg=args.beam_deg)))  # fmt: skip
    if not ops:
        raise ResolveError(
            f"no grid point is {WALL_CLEARANCE} m clear of the walls; draw a larger region"
        )
    label = f"{len(ops)} {args.kind}s on a {args.spacing_m:g} m grid, {args.colour_temp_k} K"
    return [Candidate(label=label, ops=ops)]


def _objects(
    r: ResolvedScene, region: Region, selected: list[str], category: str | None
) -> list[SceneObject]:
    """The selected objects, else those of `category` the region touches (whole rooms for a
    point or a line)."""
    ids = {surface_target(k) for k in selected}
    picked = [o for o in r.scene.objects if o.id in ids]
    if picked or category in (None, "selected"):
        return picked
    area = _area(r, region).buffer(0.05)
    want = category.lower().replace(" ", "_")
    return [
        o for o in r.scene.objects
        if (want in o.category or o.category in want) and o.id in r.poses
        and footprint(r.poses[o.id], o.dims).intersects(area)
    ]  # fmt: skip


def lights_over(
    args: LightsOver, r: ResolvedScene, region: Region, selected: list[str]
) -> list[Candidate]:
    targets = _objects(r, region, selected, args.over)
    if not targets:
        raise ResolveError(
            f"no {args.over.replace('_', ' ')} there to put lights over; select it first"
        )
    rooms = {x.id: x for x, _ in _rooms(r)}
    ops: list[Op] = []
    for o in targets:
        pose, room = r.poses.get(o.id), rooms.get(o.anchor.room_id)
        if pose is None or room is None:
            continue
        along_x = o.dims.w >= o.dims.d
        length = max(o.dims.w, o.dims.d)
        yaw = math.radians(pose.yaw)
        axis = (
            (math.cos(yaw), math.sin(yaw))
            if along_x
            else (-math.sin(yaw), math.cos(yaw))
        )
        height = (
            o.dims.h + (args.drop_above_m or PENDANT_DROP_ABOVE)
            if args.kind == "pendant"
            else None
        )
        for i in range(args.count):
            t = (i + 0.5) * length / args.count - length / 2
            x, y = pose.x + axis[0] * t, pose.y + axis[1] * t
            ops.append(AddLight(light=_light(args.kind, room_anchor(room, x, y), height_m=height,
                                             colour_temp_k=args.colour_temp_k, lumens=args.lumens)))  # fmt: skip
    if not ops:
        raise ResolveError("those objects have no position; fix their warnings first")
    what = targets[0].category.replace("_", " ")
    label = f"{args.count} {args.kind}{'s' if args.count > 1 else ''} over {len(targets)} {what}"
    return [Candidate(label=label, ops=ops)]


def _nearest_wall(r: ResolvedScene, g: BaseGeometry) -> Wall:
    dist = [
        (LineString([w.a, w.b]).distance(g) - w.thickness / 2, w) for w in r.scene.walls
    ]
    dist = [(d, w) for d, w in dist if d <= WALL_REACH]
    if not dist:
        raise ResolveError(f"no wall within {WALL_REACH} m of the region")
    return min(dist, key=lambda x: (x[0], x[1].id))[1]


def _wall_side(w: Wall, p: Point) -> str:
    (ax, ay), (bx, by) = w.a, w.b
    return "left" if (bx - ax) * (p.y - ay) - (by - ay) * (p.x - ax) > 0 else "right"


def _along_region(r: ResolvedScene, region: Region, args: LightStrip) -> tuple[Op, str]:
    g = region.geometry()
    w = _nearest_wall(r, g)
    line = LineString([w.a, w.b])
    coords = list(g.exterior.coords) if isinstance(g, Polygon) else list(g.coords)  # type: ignore[attr-defined]
    ts = [line.project(Point(p)) for p in coords]
    t0, t1 = max(min(ts), 0.0), min(max(ts), w.length)
    if t1 - t0 < 0.2:
        raise ResolveError("draw a line along the wall where the strip should run")
    c = g.centroid
    room = _room_of(r, c.x, c.y)
    anchor = WallAnchor(room_id=room.id, wall_id=w.id, side=_wall_side(w, c),  # type: ignore[arg-type]
                        offset_m=round((t0 + t1) / 2, 3), distance_from_wall_m=STRIP_SETBACK)  # fmt: skip
    length = round(t1 - t0, 3)
    light = _light("strip", anchor, length_m=length, height_m=args.height_m or STRIP_HEIGHT,
                   colour_temp_k=args.colour_temp_k, lumens=round(args.lumens_per_m * length, 1))  # fmt: skip
    return AddLight(light=light), f"{length:.2f} m strip along wall {w.id}"


def light_strip(
    args: LightStrip, r: ResolvedScene, region: Region, selected: list[str]
) -> list[Candidate]:
    targets = [
        o
        for o in _objects(r, region, selected, args.under)
        if isinstance(o.anchor, WallAnchor)
    ]
    if not targets:
        op, label = _along_region(r, region, args)
        if args.under:
            label += f" (no wall-mounted {args.under.replace('_', ' ')} found there)"
        return [Candidate(label=f"{label}, {args.colour_temp_k} K", ops=[op])]
    ops: list[Op] = []
    for o in targets:
        a = o.anchor
        assert isinstance(a, WallAnchor)
        length = round(max(o.dims.w - 0.1, 0.1), 3)
        anchor = a.model_copy(
            update={
                "distance_from_wall_m": a.distance_from_wall_m
                + max(o.dims.d - 0.08, 0.0)
            }
        )
        ops.append(AddLight(light=_light("strip", anchor, length_m=length, height_m=args.height_m or STRIP_HEIGHT,
                                         colour_temp_k=args.colour_temp_k,
                                         lumens=round(args.lumens_per_m * length, 1))))  # fmt: skip
    label = f"strips under {len(ops)} {targets[0].category.replace('_', ' ')}, {args.colour_temp_k} K"
    return [Candidate(label=label, ops=ops)]


def place_light(args: PlaceLight, r: ResolvedScene, region: Region) -> list[Candidate]:
    g = region.geometry()
    c = g.centroid
    if args.kind == "wall":
        w = _nearest_wall(r, g)
        line = LineString([w.a, w.b])
        room = _room_of(r, c.x, c.y)
        anchor: RoomAnchor | WallAnchor = WallAnchor(
            room_id=room.id, wall_id=w.id, side=_wall_side(w, c),  # type: ignore[arg-type]
            offset_m=round(line.project(c), 3), distance_from_wall_m=0.0,
        )  # fmt: skip
        where = f"on wall {w.id}"
    else:
        room = _room_of(r, c.x, c.y)
        anchor = room_anchor(room, c.x, c.y)
        where = f"in {room.label}"
    light = _light(
        args.kind,
        anchor,
        colour_temp_k=args.colour_temp_k,
        lumens=args.lumens,
        beam_deg=args.beam_deg,
    )
    return [
        Candidate(
            label=f"{args.kind.replace('_', ' ')} {where}", ops=[AddLight(light=light)]
        )
    ]
