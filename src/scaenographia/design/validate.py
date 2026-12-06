"""Located warnings for a resolved scene; run on every resolve, so after every op."""

from shapely import Polygon
from shapely.ops import unary_union

from scaenographia.design.anchors import footprint
from scaenographia.geometry.openings import swing_polygon
from scaenographia.geometry.walls import from_shape, opening_rect, polygons
from scaenographia.scene.models import EPS, Point2, Scene, SceneObject, Wall
from scaenographia.scene.resolved import Issue, ResolvedScene

WALKWAY_WIDTH = 0.8  # metres
WINDOW_CLEARANCE = 0.3  # depth in front of a window a tall item must stay out of
AREA_EPS = 1e-3  # m^2; touching is not overlapping
STRUCTURAL = ("structural", "exterior")


def _at(geom: Polygon) -> Point2:
    p = geom.representative_point()
    return (round(p.x, 3), round(p.y, 3))


def _mid(w: Wall) -> Point2:
    return ((w.a[0] + w.b[0]) / 2, (w.a[1] + w.b[1]) / 2)


def _openings(s: Scene) -> list[Issue]:
    walls = {w.id: w for w in s.walls}
    return [
        Issue(
            code="opening_off_wall",
            message=f"{o.type} {o.id} runs past the end of wall {o.wall_id}",
            ids=[o.id, o.wall_id],
            at=walls[o.wall_id].b,
        )
        for o in s.openings
        if o.offset + o.width > walls[o.wall_id].length + EPS
    ]


def _doors(
    r: ResolvedScene, walls: dict[str, Polygon], objs: dict[str, Polygon]
) -> list[Issue]:
    out: list[Issue] = []
    for og in r.openings:
        if og.swing is None:
            continue
        sector = swing_polygon(og.swing)
        obstacles = {k: v for k, v in walls.items() if k != og.wall_id} | objs
        for oid, shape in obstacles.items():
            hit = sector.intersection(shape)
            if hit.area > AREA_EPS:
                out.append(
                    Issue(
                        code="door_swing_blocked",
                        message=f"door {og.opening_id} cannot swing open past {oid}",
                        ids=[og.opening_id, oid],
                        at=_at(hit),
                    )
                )
    return out


def _windows(s: Scene, objs: dict[str, Polygon]) -> list[Issue]:
    walls = {w.id: w for w in s.walls}
    tall = {o.id: o for o in s.objects}
    out: list[Issue] = []
    for o in s.openings:
        if o.type != "window":
            continue
        zone = opening_rect(walls[o.wall_id], o, margin=WINDOW_CLEARANCE)
        for oid, shape in objs.items():
            hit = zone.intersection(shape)
            if tall[oid].dims.h > o.sill and hit.area > AREA_EPS:
                out.append(
                    Issue(
                        code="window_blocked",
                        message=f"{tall[oid].category} {oid} stands in front of window {o.id}",
                        ids=[o.id, oid],
                        at=_at(hit),
                    )
                )
    return out


def _objects(
    r: ResolvedScene,
    walls: dict[str, Polygon],
    objs: dict[str, Polygon],
    rooms: dict[str, Polygon],
) -> list[Issue]:
    by_id: dict[str, SceneObject] = {o.id: o for o in r.scene.objects}
    out: list[Issue] = []
    ids = list(objs)
    for i, oid in enumerate(ids):
        shape, obj = objs[oid], by_id[oid]
        for wid, wall in walls.items():
            hit = shape.intersection(wall)
            if hit.area > AREA_EPS:
                out.append(
                    Issue(
                        code="object_overlaps_wall",
                        message=f"{obj.category} {oid} runs into wall {wid}",
                        ids=[oid, wid],
                        at=_at(hit),
                    )
                )
        for other in ids[i + 1 :]:
            hit = shape.intersection(objs[other])
            if hit.area > AREA_EPS:
                out.append(
                    Issue(
                        code="object_overlap",
                        message=f"{obj.category} {oid} overlaps {by_id[other].category} {other}",
                        ids=[oid, other],
                        at=_at(hit),
                    )
                )
        room = rooms.get(obj.anchor.room_id)
        if room is not None and shape.difference(room).area > AREA_EPS:
            out.append(
                Issue(
                    code="object_outside_room",
                    message=f"{obj.category} {oid} is not inside room {obj.anchor.room_id}",
                    ids=[oid, obj.anchor.room_id],
                    at=_at(shape),
                )
            )
    return out


def _walkways(
    r: ResolvedScene,
    walls: dict[str, Polygon],
    objs: dict[str, Polygon],
    rooms: dict[str, Polygon],
    width: float,
) -> list[Issue]:
    """A walkway is too narrow where a disc of the walkway width cannot pass: opening the free
    floor by width/2 splits it into more pieces than it had."""
    blocked = unary_union([*walls.values(), *objs.values()])
    out: list[Issue] = []
    for rid, room in rooms.items():
        free = room.difference(blocked)
        opened = free.buffer(-width / 2).buffer(width / 2)
        parts = polygons(opened)
        if len(parts) <= len(polygons(free)):
            continue
        for gap in polygons(free.difference(opened.buffer(1e-6))):
            near = gap.buffer(1e-3)
            if sum(near.intersects(p) for p in parts) < 2:
                continue
            ids = [rid] + [oid for oid, o in objs.items() if o.distance(gap) < 1e-3]
            out.append(
                Issue(
                    code="walkway_narrow",
                    message=f"walkway narrower than {width:g} m",
                    ids=ids,
                    at=_at(gap),
                )
            )
    return out


def _structural(s: Scene, base: Scene) -> list[Issue]:
    now = {w.id: w for w in s.walls}
    out: list[Issue] = []
    for w in base.walls:
        if w.kind not in STRUCTURAL:
            continue
        cur = now.get(w.id)
        if cur is None:
            out.append(
                Issue(
                    code="structural_wall_removed",
                    severity="error",
                    message=f"{w.kind} wall {w.id} was removed",
                    ids=[w.id],
                    at=_mid(w),
                )
            )
            continue
        holes_then = [o for o in base.openings if o.wall_id == w.id]
        holes_now = [o for o in s.openings if o.wall_id == w.id]
        if cur != w or holes_now != holes_then:
            out.append(
                Issue(
                    code="structural_wall_edited",
                    message=f"{w.kind} wall {w.id} was changed; check with an engineer",
                    ids=[w.id],
                    at=_mid(cur),
                )
            )
    return out


def validate(
    r: ResolvedScene, base: Scene | None = None, walkway_width: float = WALKWAY_WIDTH
) -> list[Issue]:
    walls = {
        w.wall_id: unary_union([from_shape(p) for p in w.outline]) for w in r.walls
    }
    objs = {
        o.id: footprint(r.poses[o.id], o.dims)
        for o in r.scene.objects
        if o.id in r.poses
    }
    rooms = {
        room.id: from_shape(room.polygon)
        for room in r.rooms
        if room.polygon is not None
    }
    return [
        *_openings(r.scene),
        *_doors(r, walls, objs),
        *_windows(r.scene, objs),
        *_objects(r, walls, objs, rooms),
        *_walkways(r, walls, objs, rooms, walkway_width),
        *(_structural(r.scene, base) if base is not None else []),
    ]
