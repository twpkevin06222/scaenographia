"""Typed scene operations. Every change to a scene is one of these, appended to a variant's op
log; the scene you see is replay(base, ops). Each op applies in place to a scene replay owns.

An op whose own input is invalid (unknown id, duplicate id, an opening that does not fit its
wall) raises OpError. Consequences elsewhere (an object whose wall was removed) are left for
validation to flag; nothing is deleted except what the op names (a removed wall takes its
openings with it).
"""

import math
from typing import Annotated, Literal, Protocol

from pydantic import Field, ValidationError

from scaenographia.geometry.joins import SNAP, project
from scaenographia.scene.models import (
    EPS,
    Anchor,
    Annotation,
    Dims,
    Model,
    Opening,
    OpeningType,
    Point2,
    Room,
    RoomType,
    Scene,
    SceneObject,
    Side,
    Wall,
    WallAnchor,
    WallKind,
)


class OpError(ValueError):
    pass


class _HasId(Protocol):
    @property
    def id(self) -> str: ...


def _get[T: _HasId](items: list[T], item_id: str, what: str) -> T:
    for x in items:
        if x.id == item_id:
            return x
    raise OpError(f"unknown {what} {item_id!r}")


def _new_id(s: Scene, item_id: str) -> None:
    groups = (s.walls, s.openings, s.rooms, s.objects, s.annotations)
    if any(x.id == item_id for g in groups for x in g):
        raise OpError(f"id {item_id!r} is already used")


def _check_fit(s: Scene, o: Opening) -> None:
    wall = _get(s.walls, o.wall_id, "wall")
    if o.offset + o.width > wall.length + EPS:
        raise OpError(f"opening {o.id} runs past the end of wall {wall.id}")
    if o.sill + o.height > wall.height + EPS:
        raise OpError(f"opening {o.id} is taller than wall {wall.id}")


class SetRoomType(Model):
    op: Literal["set_room_type"] = "set_room_type"
    room_id: str
    type: RoomType

    def apply(self, s: Scene) -> None:
        _get(s.rooms, self.room_id, "room").type = self.type


class RenameRoom(Model):
    op: Literal["rename_room"] = "rename_room"
    room_id: str
    label: str

    def apply(self, s: Scene) -> None:
        _get(s.rooms, self.room_id, "room").label = self.label


class AddRoom(Model):
    """Name a space: a seed point, e.g. for the "other" room a new wall split off."""

    op: Literal["add_room"] = "add_room"
    room: Room

    def apply(self, s: Scene) -> None:
        _new_id(s, self.room.id)
        s.rooms.append(self.room.model_copy(deep=True))


class SetNorth(Model):
    op: Literal["set_north"] = "set_north"
    deg: float

    def apply(self, s: Scene) -> None:
        s.north_deg = self.deg % 360


class ScalePlan(Model):
    """Scale calibration: everything on the plan scales about the origin by `factor` (a measured
    length over its drawn length), so a draft read at the wrong scale can be fixed after it was
    accepted. Thicknesses, heights, opening widths and object sizes are real sizes and keep."""

    op: Literal["scale_plan"] = "scale_plan"
    factor: Annotated[float, Field(gt=0)]

    def apply(self, s: Scene) -> None:
        k = self.factor

        def sc(p: Point2) -> Point2:
            return (p[0] * k, p[1] * k)

        for w in s.walls:
            w.a, w.b = sc(w.a), sc(w.b)
        for o in s.openings:  # the opening's centre scales; its width is real
            o.offset = max(0.0, (o.offset + o.width / 2) * k - o.width / 2)
        for r in s.rooms:
            r.seed = sc(r.seed)
        for a in s.annotations:
            a.position = sc(a.position)
        for obj in s.objects:  # room anchors are fractions of the room: they follow
            if isinstance(obj.anchor, WallAnchor):
                obj.anchor.offset_m *= k


class AddWall(Model):
    op: Literal["add_wall"] = "add_wall"
    wall: Wall

    def apply(self, s: Scene) -> None:
        _new_id(s, self.wall.id)
        s.walls.append(self.wall.model_copy(deep=True))


def _line_cross(p: Point2, q: Point2, a: Point2, b: Point2) -> Point2 | None:
    d = (q[0] - p[0], q[1] - p[1])
    e = (b[0] - a[0], b[1] - a[1])
    den = d[0] * e[1] - d[1] * e[0]
    if abs(den) < EPS:
        return None
    t = ((a[0] - p[0]) * e[1] - (a[1] - p[1]) * e[0]) / den
    return (p[0] + d[0] * t, p[1] + d[1] * t)


class MoveWall(Model):
    """Move one or both ends. Walls that met the moved ends follow them; walls that butted
    into the wall's side are extended or trimmed to its new line."""

    op: Literal["move_wall"] = "move_wall"
    wall_id: str
    a: Point2 | None = None
    b: Point2 | None = None

    def apply(self, s: Scene) -> None:
        w = _get(s.walls, self.wall_id, "wall")
        old_a, old_b = w.a, w.b
        new_a, new_b = self.a or old_a, self.b or old_b
        if math.dist(new_a, new_b) <= EPS:
            raise OpError(f"wall {w.id} would have zero length")
        followers: list[tuple[Wall, Point2, Point2]] = []
        for o in s.walls:
            if o.id == w.id:
                continue
            ends = [o.a, o.b]
            for i, p in enumerate(ends):
                if math.dist(p, old_a) <= SNAP:
                    ends[i] = new_a
                elif math.dist(p, old_b) <= SNAP:
                    ends[i] = new_b
                else:
                    t, _, off = project(p, old_a, old_b)
                    if off <= SNAP < t < w.length - SNAP:
                        ends[i] = _line_cross(o.a, o.b, new_a, new_b) or p
            if ends != [o.a, o.b]:
                if math.dist(ends[0], ends[1]) <= EPS:
                    raise OpError(f"moving wall {w.id} would collapse wall {o.id}")
                followers.append((o, ends[0], ends[1]))
        w.a, w.b = new_a, new_b
        for o, a, b in followers:
            o.a, o.b = a, b


class RemoveWall(Model):
    op: Literal["remove_wall"] = "remove_wall"
    wall_id: str

    def apply(self, s: Scene) -> None:
        s.walls.remove(_get(s.walls, self.wall_id, "wall"))
        s.openings = [o for o in s.openings if o.wall_id != self.wall_id]


class SetWallKind(Model):
    op: Literal["set_wall_kind"] = "set_wall_kind"
    wall_id: str
    kind: WallKind

    def apply(self, s: Scene) -> None:
        _get(s.walls, self.wall_id, "wall").kind = self.kind


class AddOpening(Model):
    op: Literal["add_opening"] = "add_opening"
    opening: Opening

    def apply(self, s: Scene) -> None:
        _new_id(s, self.opening.id)
        _check_fit(s, self.opening)
        s.openings.append(self.opening.model_copy(deep=True))


class UpdateOpening(Model):
    """Change the given fields; fields left out stay as they are."""

    op: Literal["update_opening"] = "update_opening"
    opening_id: str
    wall_id: str | None = None
    type: OpeningType | None = None
    offset: float | None = None
    width: float | None = None
    height: float | None = None
    sill: float | None = None
    hinge_side: Side | None = None
    opens: Literal["in", "out"] | None = None

    def apply(self, s: Scene) -> None:
        old = _get(s.openings, self.opening_id, "opening")
        changes = self.model_dump(exclude={"op", "opening_id"}, exclude_none=True)
        try:
            new = Opening.model_validate(old.model_dump() | changes)
        except ValidationError as e:
            raise OpError(f"opening {old.id}: {e}") from None
        _check_fit(s, new)
        s.openings[s.openings.index(old)] = new


class RemoveOpening(Model):
    op: Literal["remove_opening"] = "remove_opening"
    opening_id: str

    def apply(self, s: Scene) -> None:
        s.openings.remove(_get(s.openings, self.opening_id, "opening"))


class PlaceObject(Model):
    op: Literal["place_object"] = "place_object"
    object: SceneObject

    def apply(self, s: Scene) -> None:
        _new_id(s, self.object.id)
        s.objects.append(self.object.model_copy(deep=True))


class MoveObject(Model):
    op: Literal["move_object"] = "move_object"
    object_id: str
    anchor: Anchor

    def apply(self, s: Scene) -> None:
        _get(s.objects, self.object_id, "object").anchor = self.anchor.model_copy(
            deep=True
        )


class RotateObject(Model):
    """Set the rotation: relative to the wall for wall anchors, absolute for room anchors."""

    op: Literal["rotate_object"] = "rotate_object"
    object_id: str
    yaw: float

    def apply(self, s: Scene) -> None:
        anchor = _get(s.objects, self.object_id, "object").anchor
        if isinstance(anchor, WallAnchor):
            anchor.yaw_rel = self.yaw
        else:
            anchor.yaw = self.yaw


class ResizeObject(Model):
    op: Literal["resize_object"] = "resize_object"
    object_id: str
    dims: Dims

    def apply(self, s: Scene) -> None:
        _get(s.objects, self.object_id, "object").dims = self.dims.model_copy()


class RemoveObject(Model):
    op: Literal["remove_object"] = "remove_object"
    object_id: str

    def apply(self, s: Scene) -> None:
        s.objects.remove(_get(s.objects, self.object_id, "object"))


class AddAnnotation(Model):
    op: Literal["add_annotation"] = "add_annotation"
    annotation: Annotation

    def apply(self, s: Scene) -> None:
        _new_id(s, self.annotation.id)
        s.annotations.append(self.annotation.model_copy(deep=True))


class UpdateAnnotation(Model):
    op: Literal["update_annotation"] = "update_annotation"
    annotation_id: str
    position: Point2 | None = None
    text: str | None = None
    status: Literal["open", "resolved"] | None = None

    def apply(self, s: Scene) -> None:
        a = _get(s.annotations, self.annotation_id, "annotation")
        a.position = self.position or a.position
        a.text = self.text if self.text is not None else a.text
        a.status = self.status or a.status


Op = Annotated[
    SetRoomType
    | RenameRoom
    | AddRoom
    | SetNorth
    | ScalePlan
    | AddWall
    | MoveWall
    | RemoveWall
    | SetWallKind
    | AddOpening
    | UpdateOpening
    | RemoveOpening
    | PlaceObject
    | MoveObject
    | RotateObject
    | ResizeObject
    | RemoveObject
    | AddAnnotation
    | UpdateAnnotation,
    Field(discriminator="op"),
]
