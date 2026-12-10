"""Typed scene operations. Every change to a scene is one of these, appended to a variant's op
log; the scene you see is replay(base, ops). Each op applies in place to a scene replay owns.

An op whose own input is invalid (unknown id, duplicate id, an opening that does not fit its
wall) raises OpError. Consequences elsewhere (an object whose wall was removed) are left for
validation to flag; nothing is deleted except what the op names (a removed wall takes its
openings with it).
"""

import math
import re
from typing import Annotated, Literal, Protocol

from pydantic import Field, ValidationError

from scaenographia.geometry.joins import SNAP, project
from scaenographia.scene.models import (
    EPS,
    Anchor,
    Annotation,
    BuiltInFamily,
    BuiltInModule,
    BuiltInRun,
    Dimension,
    Dims,
    Light,
    LightKind,
    Material,
    Model,
    Opening,
    OpeningType,
    Point2,
    Positive,
    Role,
    Room,
    RoomType,
    Scene,
    SceneObject,
    Side,
    Site,
    Style,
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
    groups = (s.walls, s.openings, s.rooms, s.objects, s.annotations, s.dimensions)
    if any(x.id == item_id for g in groups for x in g):
        raise OpError(f"id {item_id!r} is already used")


def _check_fit(s: Scene, o: Opening) -> None:
    wall = _get(s.walls, o.wall_id, "wall")
    if wall.kind == "boundary":
        raise OpError(f"wall {wall.id} is a boundary line: it has no doors or windows")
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
        for d in s.dimensions:
            d.a, d.b = sc(d.a), sc(d.b)
        for (
            run
        ) in s.builtins:  # its start moves with the wall; its length is a real size
            run.start_m *= k
        for obj in [*s.objects, *s.lights]:  # room anchors are fractions of the room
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


class TidyWalls(Model):
    """A drafted plan's clean-up as one undoable step: walls given here replace the walls with
    their ids (openings keep their place in the plan), walls in removed go. Removed walls must
    carry no openings."""

    op: Literal["tidy_walls"] = "tidy_walls"
    walls: list[Wall]
    removed: list[str] = Field(default_factory=list[str])

    def apply(self, s: Scene) -> None:
        for w in self.walls:
            old = _get(s.walls, w.id, "wall")
            s.walls[s.walls.index(old)] = w.model_copy(deep=True)
            shift = project(old.a, w.a, w.b)[
                0
            ]  # offsets count from a, which may have moved
            for o in s.openings:
                if o.wall_id == w.id:
                    o.offset = round(o.offset + shift, 9)
        for i in self.removed:
            s.walls.remove(_get(s.walls, i, "wall"))
            if any(o.wall_id == i for o in s.openings):
                raise OpError(f"wall {i} has openings: it cannot be removed by tidying")
        for o in s.openings:
            _check_fit(s, o)


class SetWallKind(Model):
    op: Literal["set_wall_kind"] = "set_wall_kind"
    wall_id: str
    kind: WallKind

    def apply(self, s: Scene) -> None:
        if self.kind == "boundary" and any(
            o.wall_id == self.wall_id for o in s.openings
        ):
            raise OpError(
                f"wall {self.wall_id} has doors or windows: remove them first"
            )
        _get(s.walls, self.wall_id, "wall").kind = self.kind


class SetWallHeight(Model):
    """Floor-to-ceiling height of a wall, e.g. an as-built ceiling height measured on site."""

    op: Literal["set_wall_height"] = "set_wall_height"
    wall_id: str
    height: Annotated[float, Field(gt=0)]

    def apply(self, s: Scene) -> None:
        w = _get(s.walls, self.wall_id, "wall")
        too_tall = [
            o.id
            for o in s.openings
            if o.wall_id == w.id and o.sill + o.height > self.height
        ]
        if too_tall:
            raise OpError(
                f"wall {w.id} at {self.height:.2f} m would cut openings {too_tall}"
            )
        w.height = self.height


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


class SwapObjectDesign(Model):
    """Another design for the same object: a new asset in the same footprint and anchor, so it
    stays where it was on the plan. The height follows the new asset."""

    op: Literal["swap_object_design"] = "swap_object_design"
    object_id: str
    asset_id: str
    category: str | None = None
    h: Positive | None = None

    def apply(self, s: Scene) -> None:
        o = _get(s.objects, self.object_id, "object")
        o.asset_id = self.asset_id
        o.category = self.category or o.category
        if self.h is not None:
            o.dims = o.dims.model_copy(update={"h": self.h})


# Surface keys (see styling/surfaces.py); the id must name something in the scene.
_SURFACE = re.compile(
    r"^(?:wall:(?P<wall>[^:]+):[ab]|(?:floor|ceiling|skirting):(?P<room>[^:]+)"
    r"|door_frame:(?P<opening>[^:]+)|object:(?P<object>[^:]+):[a-z_]+"
    r"|builtin:(?P<builtin>[^:]+):(?:front|top))$"
)


def _check_surface(s: Scene, key: str) -> None:
    m = _SURFACE.match(key)
    if not m:
        raise OpError(f"bad surface key {key!r}")
    groups = {
        "wall": s.walls,
        "room": s.rooms,
        "opening": s.openings,
        "object": s.objects,
        "builtin": s.builtins,
    }
    for name, items in groups.items():
        if m[name]:
            _get(items, m[name], name)


class AddBuiltIn(Model):
    """A built-in run; with no modules, they are laid out for its length."""

    op: Literal["add_builtin"] = "add_builtin"
    run: BuiltInRun

    def apply(self, s: Scene) -> None:
        _new_id(s, self.run.id)
        s.builtins.append(_laid_out(self.run, s))


def _laid_out(run: BuiltInRun, s: Scene) -> BuiltInRun:
    from scaenographia.fixtures.builtins import LayoutError, check, layout

    _get(s.walls, run.wall_id, "wall")
    try:
        modules = run.modules or layout(run.family, run.length_m)
    except LayoutError as e:
        raise OpError(str(e)) from None
    problem = check(run.family, run.length_m, modules)
    if problem:
        raise OpError(f"{run.family} {run.id}: {problem}")
    return run.model_copy(
        update={"modules": [m.model_copy() for m in modules]}, deep=True
    )


class UpdateBuiltIn(Model):
    """Change the given fields. A new length or family lays the modules out again unless
    modules are given too."""

    op: Literal["update_builtin"] = "update_builtin"
    run_id: str
    family: BuiltInFamily | None = None
    wall_id: str | None = None
    side: Side | None = None
    start_m: float | None = None
    length_m: float | None = None
    modules: list[BuiltInModule] | None = None
    upper: bool | None = None

    def apply(self, s: Scene) -> None:
        old = _get(s.builtins, self.run_id, "built-in")
        changes = self.model_dump(exclude={"op", "run_id"}, exclude_none=True)
        if ("length_m" in changes or "family" in changes) and self.modules is None:
            changes["modules"] = []
        try:
            new = BuiltInRun.model_validate(old.model_dump() | changes)
        except ValidationError as e:
            raise OpError(f"built-in {old.id}: {e}") from None
        s.builtins[s.builtins.index(old)] = _laid_out(new, s)


class RemoveBuiltIn(Model):
    op: Literal["remove_builtin"] = "remove_builtin"
    run_id: str

    def apply(self, s: Scene) -> None:
        s.builtins.remove(_get(s.builtins, self.run_id, "built-in"))


class AddLight(Model):
    op: Literal["add_light"] = "add_light"
    light: Light

    def apply(self, s: Scene) -> None:
        _new_id(s, self.light.id)
        s.lights.append(self.light.model_copy(deep=True))


class UpdateLight(Model):
    """Change the given fields; fields left out stay as they are."""

    op: Literal["update_light"] = "update_light"
    light_id: str
    kind: LightKind | None = None
    anchor: Anchor | None = None
    height_m: float | None = None
    colour_temp_k: int | None = None
    lumens: float | None = None
    beam_deg: float | None = None
    length_m: float | None = None
    fixture_asset_id: str | None = None

    def apply(self, s: Scene) -> None:
        old = _get(s.lights, self.light_id, "light")
        changes = self.model_dump(exclude={"op", "light_id"}, exclude_none=True)
        try:
            new = Light.model_validate(old.model_dump() | changes)
        except ValidationError as e:
            raise OpError(f"light {old.id}: {e}") from None
        s.lights[s.lights.index(old)] = new


class RemoveLight(Model):
    op: Literal["remove_light"] = "remove_light"
    light_id: str

    def apply(self, s: Scene) -> None:
        s.lights.remove(_get(s.lights, self.light_id, "light"))


class SetSite(Model):
    """Where the house is, for daylight; None: the default site."""

    op: Literal["set_site"] = "set_site"
    site: Site | None

    def apply(self, s: Scene) -> None:
        s.site = self.site.model_copy() if self.site else None


class AddMaterial(Model):
    """Add a material to the scene (an exact colour the mapper made); replaces one with its id."""

    op: Literal["add_material"] = "add_material"
    material: Material

    def apply(self, s: Scene) -> None:
        s.materials = [m for m in s.materials if m.id != self.material.id]
        s.materials.append(self.material.model_copy(deep=True))


class SetStyle(Model):
    """Add a style to the scene, or replace the one with its id."""

    op: Literal["set_style"] = "set_style"
    style: Style

    def apply(self, s: Scene) -> None:
        s.styles = [x for x in s.styles if x.id != self.style.id]
        s.styles.append(self.style.model_copy(deep=True))


class SetMaterial(Model):
    """Override one surface's material; None goes back to what the styles give it. `material`
    adds that material to the scene in the same op (a baked texture made for this surface),
    so one undo takes both back."""

    op: Literal["set_material"] = "set_material"
    surface: str
    material_id: str | None
    material: Material | None = None

    def apply(self, s: Scene) -> None:
        _check_surface(s, self.surface)
        if self.material is not None:
            if self.material.id != self.material_id:
                raise OpError(
                    f"set_material: material {self.material.id!r} is not {self.material_id!r}"
                )
            s.materials = [m for m in s.materials if m.id != self.material.id]
            s.materials.append(self.material.model_copy(deep=True))
        if self.material_id is None:
            s.surface_materials.pop(self.surface, None)
        else:
            s.surface_materials[self.surface] = self.material_id


class SetSurfaceRole(Model):
    """Give a surface another role (e.g. make a wall face the accent wall); None: its own."""

    op: Literal["set_surface_role"] = "set_surface_role"
    surface: str
    role: Role | None

    def apply(self, s: Scene) -> None:
        _check_surface(s, self.surface)
        if self.role is None:
            s.surface_roles.pop(self.surface, None)
        else:
            s.surface_roles[self.surface] = self.role


class ApplyStyle(Model):
    """Use a style for the whole house, one room, or the surfaces of a region. None as the
    style id removes it at that scope."""

    op: Literal["apply_style"] = "apply_style"
    style_id: str | None
    scope: Literal["house", "room", "region"]
    room_id: str | None = None
    surfaces: list[str] = Field(default_factory=list)

    def apply(self, s: Scene) -> None:
        if self.scope == "house":
            s.house_style = self.style_id
        elif self.scope == "room":
            if not self.room_id:
                raise OpError("apply_style to a room needs room_id")
            _get(s.rooms, self.room_id, "room").style_id = self.style_id
        else:
            if not self.surfaces:
                raise OpError("apply_style to a region needs its surfaces")
            for key in self.surfaces:
                _check_surface(s, key)
                if self.style_id is None:
                    s.surface_styles.pop(key, None)
                else:
                    s.surface_styles[key] = self.style_id


class AddAnnotation(Model):
    op: Literal["add_annotation"] = "add_annotation"
    annotation: Annotation

    def apply(self, s: Scene) -> None:
        _new_id(s, self.annotation.id)
        if self.annotation.object_id is not None:
            _get(s.objects, self.annotation.object_id, "object")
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


class AddDimension(Model):
    op: Literal["add_dimension"] = "add_dimension"
    dimension: Dimension

    def apply(self, s: Scene) -> None:
        _new_id(s, self.dimension.id)
        s.dimensions.append(self.dimension.model_copy(deep=True))


class RemoveDimension(Model):
    op: Literal["remove_dimension"] = "remove_dimension"
    dimension_id: str

    def apply(self, s: Scene) -> None:
        s.dimensions.remove(_get(s.dimensions, self.dimension_id, "dimension line"))


Op = Annotated[
    SetRoomType
    | RenameRoom
    | AddRoom
    | SetNorth
    | ScalePlan
    | AddWall
    | MoveWall
    | RemoveWall
    | TidyWalls
    | SetWallKind
    | SetWallHeight
    | AddOpening
    | UpdateOpening
    | RemoveOpening
    | PlaceObject
    | MoveObject
    | RotateObject
    | ResizeObject
    | RemoveObject
    | SwapObjectDesign
    | AddBuiltIn
    | UpdateBuiltIn
    | RemoveBuiltIn
    | AddLight
    | UpdateLight
    | RemoveLight
    | SetSite
    | AddMaterial
    | SetStyle
    | SetMaterial
    | SetSurfaceRole
    | ApplyStyle
    | AddAnnotation
    | UpdateAnnotation
    | AddDimension
    | RemoveDimension,
    Field(discriminator="op"),
]
