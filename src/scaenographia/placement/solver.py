"""Deterministic placement: (relation, target) -> pose, checked against the room and other objects.

Conventions (metres, plan coordinates): north is -y, east is +x. An object's footprint is its
bbox (width dx along local x, depth dy along local y); its front faces local +y. yaw_deg turns
local +x towards plan +y, so the front points at (-sin yaw, cos yaw).
"""

import json
import math
from pathlib import Path

from pydantic import BaseModel
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.polygon import orient

from scaenographia.placement.tools import (
    AddObject,
    DeleteObject,
    MoveObject,
    RotateObject,
)
from scaenographia.scene.legacy import Room, Scene, SceneObject

CATALOG = Path(__file__).resolve().parents[3] / "assets" / "catalog.json"
COMPASS = {"n": (0.0, -1.0), "s": (0.0, 1.0), "e": (1.0, 0.0), "w": (-1.0, 0.0)}
CORNER_DIRS = {
    "ne": (1.0, -1.0),
    "nw": (-1.0, -1.0),
    "se": (1.0, 1.0),
    "sw": (-1.0, 1.0),
}
NAMES = {"n": "north", "s": "south", "e": "east", "w": "west"}
GAP = 0.02  # clearance from walls and between objects
DOOR_CLEARANCE = 0.9  # keep this deep a zone free on both sides of every door
SLIDE_STEP = 0.1
FACING_DISTANCES = (2.5, 2.0, 1.5, 1.2, 1.0, 0.8, 0.6)


class PlacementError(ValueError):
    """The request is valid but the object cannot be placed; the message says why."""


class CatalogItem(BaseModel):
    glb: str
    size: tuple[float, float, float]
    # Gap in front of what it faces, for pieces that sit close (a coffee table before a sofa);
    # without it, facing tries comfortable viewing distances, farthest first (a sofa before a TV).
    facing_distance: float | None = None


def load_catalog(path: Path = CATALOG) -> dict[str, CatalogItem]:
    raw = json.loads(path.read_text())
    return {
        k: CatalogItem.model_validate(v)
        for k, v in raw.items()
        if not k.startswith("_")
    }


def front(yaw_deg: float) -> tuple[float, float]:
    t = math.radians(yaw_deg)
    return (-math.sin(t), math.cos(t))


def yaw_towards(d: tuple[float, float]) -> float:
    """Yaw whose front points along d."""
    return math.degrees(math.atan2(-d[0], d[1])) % 360


def footprint(x: float, y: float, yaw_deg: float, dx: float, dy: float) -> Polygon:
    t = math.radians(yaw_deg)
    c, s = math.cos(t), math.sin(t)
    corners = [
        (-dx / 2, -dy / 2),
        (dx / 2, -dy / 2),
        (dx / 2, dy / 2),
        (-dx / 2, dy / 2),
    ]
    return Polygon([(x + u * c - v * s, y + u * s + v * c) for u, v in corners])


def _object_footprint(o: SceneObject) -> Polygon:
    return footprint(o.pos[0], o.pos[1], o.yaw_deg, o.bbox[0], o.bbox[1])


class Placer:
    """Placement against one scene snapshot; every check uses the room's usable floor."""

    def __init__(self, scene: Scene):
        self.scene = scene
        self.inset = max((w.thickness for w in scene.walls), default=0.0) / 2 + GAP
        walls = {w.id: w for w in scene.walls}
        self.doors = []
        for o in scene.openings:
            if o.type != "door" or o.wall_id not in walls:
                continue
            w = walls[o.wall_id]
            ux, uy = (w.b[0] - w.a[0]) / w.length, (w.b[1] - w.a[1]) / w.length
            p0 = (w.a[0] + ux * o.offset, w.a[1] + uy * o.offset)
            p1 = (
                w.a[0] + ux * (o.offset + o.width),
                w.a[1] + uy * (o.offset + o.width),
            )
            self.doors.append(
                LineString([p0, p1]).buffer(DOOR_CLEARANCE, cap_style="flat")
            )

    def room(self, room_id: str) -> Room:
        room = next((r for r in self.scene.rooms if r.id == room_id), None)
        if room is None:
            raise PlacementError(f"unknown room {room_id!r}")
        return room

    def floor(self, room: Room) -> Polygon:
        floor = orient(Polygon(room.polygon), 1.0).buffer(
            -self.inset, join_style="mitre"
        )
        if floor.is_empty or floor.geom_type != "Polygon":
            raise PlacementError(
                f"{room.label} has no usable floor after wall thickness"
            )
        return orient(floor, 1.0)

    def problem(self, fp: Polygon, floor: Polygon, skip: str | None) -> str | None:
        """Why footprint fp cannot go here, or None if it fits."""
        if not floor.buffer(1e-6).covers(fp):
            return "it would cross the room's walls"
        for o in self.scene.objects:
            if o.id != skip and fp.intersection(_object_footprint(o)).area > 1e-6:
                return f"it would overlap {o.id}"
        if any(fp.intersection(d).area > 1e-6 for d in self.doors):
            return "it would block a door"
        return None

    def first_fit(self, candidates, floor: Polygon, size, skip: str | None, what: str):
        """First (x, y, yaw) candidate whose footprint fits; else the first candidate's problem."""
        first_problem = None
        for x, y, yaw in candidates:
            p = self.problem(footprint(x, y, yaw, size[0], size[1]), floor, skip)
            if p is None:
                return x, y, yaw
            first_problem = first_problem or p
        raise PlacementError(f"{what}: {first_problem or 'no candidate position'}")

    def place(
        self,
        room_id: str,
        relation: str,
        target: str | None,
        size,
        yaw_now: float,
        skip: str | None,
        label: str,
        near: float | None = None,
    ):
        room = self.room(room_id)
        floor = self.floor(room)
        dx, dy = size[0], size[1]
        what = f"{label} ({dx:.2f} x {dy:.2f} m) does not fit"

        if relation == "against_wall":
            direction = COMPASS[target]
            ring = list(floor.exterior.coords)[:-1]
            edges = []
            for a, b in zip(ring, ring[1:] + ring[:1], strict=True):
                length = math.dist(a, b)
                if length < 1e-6:
                    continue
                normal = (
                    (b[1] - a[1]) / length,
                    -(b[0] - a[0]) / length,
                )  # outward, CCW ring
                edges.append(
                    (
                        normal[0] * direction[0] + normal[1] * direction[1],
                        length,
                        a,
                        b,
                        normal,
                    )
                )
            score, length, a, b, normal = max(
                edges, key=lambda e: (round(e[0], 3), e[1])
            )
            what = f"{what} against the {NAMES[target]} wall of {room.label}"
            if score < 0.7:
                raise PlacementError(f"{room.label} has no wall facing {NAMES[target]}")
            if length < dx:
                raise PlacementError(f"{what}: that wall is {length:.2f} m long")
            yaw = yaw_towards((-normal[0], -normal[1]))
            u = ((b[0] - a[0]) / length, (b[1] - a[1]) / length)
            mid = length / 2
            # Slide outwards from the wall's middle until it fits: 0, +0.1, -0.1, +0.2, ...
            steps = int((length - dx) / 2 / SLIDE_STEP) + 1
            offsets = [0.0] + [
                s * k * SLIDE_STEP for k in range(1, steps + 1) for s in (1, -1)
            ]
            candidates = []
            for off in offsets:
                t = min(max(mid + off, dx / 2), length - dx / 2)
                cx = a[0] + u[0] * t - normal[0] * dy / 2
                cy = a[1] + u[1] * t - normal[1] * dy / 2
                candidates.append((cx, cy, yaw))
            return self.first_fit(candidates, floor, size, skip, what)

        if relation == "center":
            c = (
                floor.centroid
                if floor.contains(floor.centroid)
                else floor.representative_point()
            )
            # Taken (e.g. an open-plan room with a second centre piece): slide along the room's
            # long axis, nearest first, as against_wall slides along its wall.
            x0, y0, x1, y1 = floor.bounds
            axis, half = (
                ((1, 0), (x1 - x0) / 2)
                if x1 - x0 >= y1 - y0
                else ((0, 1), (y1 - y0) / 2)
            )
            offsets = [0.0] + [
                sg * k * SLIDE_STEP
                for k in range(1, int(half / SLIDE_STEP) + 1)
                for sg in (1, -1)
            ]
            return self.first_fit(
                [(c.x + axis[0] * o, c.y + axis[1] * o, yaw_now) for o in offsets],
                floor,
                size,
                skip,
                f"{what} in the centre of {room.label}",
            )

        if relation == "corner":
            sx, sy = CORNER_DIRS[target]
            cx, cy = max(floor.exterior.coords, key=lambda p: p[0] * sx + p[1] * sy)
            yaw = (
                0.0 if sy < 0 else 180.0
            )  # back to the north/south wall, facing into the room
            pos = (cx - sx * dx / 2, cy - sy * dy / 2)
            return self.first_fit(
                [(*pos, yaw)],
                floor,
                size,
                skip,
                f"{what} in the {target} corner of {room.label}",
            )

        # An id, or a category: the newest object of it, so a request can refer to what it just added.
        other = next((o for o in self.scene.objects if o.id == target), None) or next(
            (o for o in reversed(self.scene.objects) if o.category == target), None
        )
        if other is None:
            raise PlacementError(
                f"no object or category {target!r} to place {label} {relation.replace('_', ' ')}"
            )
        ox, oy = other.pos[0], other.pos[1]
        f = front(other.yaw_deg)
        what = f"{what} {relation.replace('_', ' ')} {target}"

        if relation == "facing":
            # In front of the target, turned back towards it: at the piece's own facing_distance,
            # then a little farther; otherwise viewing distances, farthest first.
            yaw = yaw_towards((-f[0], -f[1]))
            distances = (
                (near, near + 0.15, near + 0.3, *sorted(FACING_DISTANCES))
                if near is not None
                else FACING_DISTANCES
            )
            candidates = [
                (
                    ox + f[0] * (other.bbox[1] / 2 + d + dy / 2),
                    oy + f[1] * (other.bbox[1] / 2 + d + dy / 2),
                    yaw,
                )
                for d in distances
            ]
            return self.first_fit(candidates, floor, size, skip, what)

        if relation == "next_to":
            # Same orientation, backs aligned, on the target's right then left.
            r = (
                math.cos(math.radians(other.yaw_deg)),
                math.sin(math.radians(other.yaw_deg)),
            )
            shift = (dy - other.bbox[1]) / 2
            candidates = []
            for gap in (0.05, 0.3):
                for side in (1, -1):
                    d = side * (other.bbox[0] / 2 + gap + dx / 2)
                    candidates.append(
                        (
                            ox + r[0] * d + f[0] * shift,
                            oy + r[1] * d + f[1] * shift,
                            other.yaw_deg,
                        )
                    )
            return self.first_fit(candidates, floor, size, skip, what)

        if relation == "around":
            # Places along the target's long sides (alternating), then its ends; each faces the target.
            r = (
                math.cos(math.radians(other.yaw_deg)),
                math.sin(math.radians(other.yaw_deg)),
            )
            sides = [
                (f, r, other.bbox[1], other.bbox[0]),
                (r, f, other.bbox[0], other.bbox[1]),
            ]
            if other.bbox[1] > other.bbox[0]:
                sides.reverse()  # long side first
            candidates = []
            for out, along, depth, length in sides:
                n = max(int(length / (dx + 0.1)), 1)
                for i in range(n):
                    a = (i - (n - 1) / 2) * length / n
                    for sg in (1, -1):
                        d = sg * (depth / 2 + 0.05 + dy / 2)
                        candidates.append((
                            ox + out[0] * d + along[0] * a, oy + out[1] * d + along[1] * a,
                            yaw_towards((-sg * out[0], -sg * out[1])),
                        ))  # fmt: skip
            return self.first_fit(candidates, floor, size, skip, what)

        raise PlacementError(f"unknown relation {relation!r}")


def _room_of(scene: Scene, obj: SceneObject) -> str | None:
    if obj.room_id:
        return obj.room_id
    p = Point(obj.pos[0], obj.pos[1])
    return next((r.id for r in scene.rooms if Polygon(r.polygon).covers(p)), None)


def apply_call(
    scene: Scene, call, catalog: dict[str, CatalogItem]
) -> tuple[Scene, str]:
    """Apply one validated tool call; returns the new scene and a one-line description."""
    placer = Placer(scene)
    objects = {o.id: o for o in scene.objects}

    if isinstance(call, AddObject):
        item = catalog.get(call.category)
        if item is None:
            raise PlacementError(f"unknown category {call.category!r}")
        n = 1
        while f"{call.category}-{n}" in objects:
            n += 1
        new_id = f"{call.category}-{n}"
        x, y, yaw = placer.place(
            call.room_id,
            call.relation,
            call.target,
            item.size,
            0.0,
            None,
            call.category,
            item.facing_distance,
        )
        obj = SceneObject(
            id=new_id,
            category=call.category,
            asset=item.glb,
            room_id=call.room_id,
            pos=(x, y, 0.0),
            yaw_deg=yaw,
            bbox=item.size,
            source="prompt",
        )
        where = f"{call.relation.replace('_', ' ')} {call.target or ''}".strip()
        return scene.model_copy(
            update={"objects": [*scene.objects, obj]}
        ), f"added {new_id} ({where})"

    obj = objects.get(call.object_id)
    if obj is None:
        raise PlacementError(f"unknown object {call.object_id!r}")

    if isinstance(call, DeleteObject):
        return scene.model_copy(
            update={"objects": [o for o in scene.objects if o.id != obj.id]}
        ), f"deleted {obj.id}"

    if isinstance(call, MoveObject):
        x, y, yaw = placer.place(
            call.room_id,
            call.relation,
            call.target,
            obj.bbox,
            obj.yaw_deg,
            obj.id,
            obj.id,
            item.facing_distance if (item := catalog.get(obj.category)) else None,
        )
        moved = obj.model_copy(
            update={"pos": (x, y, obj.pos[2]), "yaw_deg": yaw, "room_id": call.room_id}
        )
        where = f"{call.relation.replace('_', ' ')} {call.target or ''}".strip()
        note = f"moved {obj.id} ({where})"
    elif isinstance(call, RotateObject):
        yaw = (obj.yaw_deg + call.delta_deg) % 360
        room_id = _room_of(scene, obj)
        if room_id is None:
            raise PlacementError(f"{obj.id} is not inside any room")
        fp = footprint(obj.pos[0], obj.pos[1], yaw, obj.bbox[0], obj.bbox[1])
        problem = placer.problem(fp, placer.floor(placer.room(room_id)), obj.id)
        if problem:
            raise PlacementError(
                f"cannot rotate {obj.id} by {call.delta_deg:g} degrees: {problem}"
            )
        moved = obj.model_copy(update={"yaw_deg": yaw})
        note = f"rotated {obj.id} by {call.delta_deg:g} degrees"
    else:
        raise PlacementError(f"unsupported call {call!r}")
    return scene.model_copy(
        update={"objects": [moved if o.id == obj.id else o for o in scene.objects]}
    ), note


def apply_calls(
    scene: Scene, calls, catalog: dict[str, CatalogItem]
) -> tuple[Scene, list[str]]:
    """All or nothing: the first call that cannot be placed raises and the scene is unchanged."""
    notes = []
    for call in calls:
        scene, note = apply_call(scene, call, catalog)
        notes.append(note)
    return Scene.model_validate(
        scene.model_dump()
    ), notes  # re-run scene validation on the result
