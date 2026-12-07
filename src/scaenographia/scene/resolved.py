"""The resolved scene: replay(base, ops) plus everything derived from it, built once in Python.

The 2D editor, the 3D view and every exporter read these; no client recomputes geometry.
"""

from typing import Literal

from pydantic import Field

from scaenographia.scene.models import (
    Hex,
    LightKind,
    Material,
    Model,
    Point2,
    Role,
    RoomType,
    Scene,
)

Ring = list[Point2]


class Shape(Model):
    """A polygon: CCW exterior ring and CW holes, not closed (last point != first)."""

    exterior: Ring
    holes: list[Ring] = Field(default_factory=list)


class DerivedRoom(Model):
    id: str
    label: str
    type: RoomType
    seed: Point2
    polygon: Shape | None = Field(
        description="Face of the wall centrelines the seed lands in; None if in none."
    )
    area: float
    wall_ids: list[str] = Field(
        default_factory=list,
        description="Walls on the room's boundary or standing inside it.",
    )
    auto: bool = Field(description="A face no seed claimed, given an id of its own.")


class Pose(Model):
    x: float
    y: float
    yaw: float = Field(
        description="Degrees CCW; the object's front faces this rotated +y."
    )


class Swing(Model):
    hinge: Point2
    radius: float
    start_deg: float = Field(description="Arc runs CCW from start_deg to end_deg.")
    end_deg: float


class OpeningGeometry(Model):
    opening_id: str
    wall_id: str
    a: Point2 = Field(description="Jamb nearer wall.a, on the centreline.")
    b: Point2
    swing: Swing | None = Field(description="Hinged doors only.")


class WallGeometry(Model):
    wall_id: str
    footprint: Shape = Field(
        description="Plan outline with its joins, before openings."
    )
    outline: list[Shape] = Field(description="Footprint with the openings cut out.")


class WallMesh(Model):
    """Triangle mesh in plan coordinates, z up (glTF/three.js swap y and z). Clients get only
    the key and fetch the mesh as GLB (GET .../walls/<key>.glb): the key is a hash of the
    wall's inputs, so an unchanged wall keeps its key, and its download, across edits."""

    wall_id: str
    key: str
    a: Point2 = Field(
        (0.0, 0.0), exclude=True
    )  # the wall's ends, for face sides and UVs
    b: Point2 = Field((1.0, 0.0), exclude=True)
    vertices: list[float] = Field(exclude=True, description="Flat x, y, z triples.")
    faces: list[int] = Field(
        exclude=True, description="Flat vertex-index triples, CCW seen from outside."
    )


SurfaceSource = Literal["override", "surface_style", "room", "house", "default", "none"]


class ResolvedLight(Model):
    """A light where it ends up: plan x, y, height z above the floor (metres)."""

    kind: LightKind
    room_id: str
    x: float
    y: float
    z: float
    yaw: float = Field(
        description="Degrees CCW; a wall light or strip faces this rotated +y."
    )
    colour: Hex = Field(description="Its colour temperature as sRGB.")
    lumens: float
    beam_deg: float
    length_m: float


class ResolvedModule(Model):
    """One module of a built-in run, placed: a box w wide, d deep, h high, its bottom z above
    the floor, its front facing rotated +y. symbol: plan polylines, in plan coordinates."""

    kind: str
    x: float
    y: float
    yaw: float
    w: float
    d: float
    h: float
    z: float
    symbol: list[list[Point2]]


class ResolvedBuiltIn(Model):
    family: str
    room_id: str
    modules: list[ResolvedModule] = Field(
        description="Base run first, then wall units."
    )


class ResolvedSurface(Model):
    """A surface's role and the material the style hierarchy gave it."""

    role: Role | None = Field(
        description="None: an object no style recolours (a table)."
    )
    room_id: str | None = Field(description="The room it faces; None outside.")
    material_id: str | None = Field(description="None: keep the model's own look.")
    source: SurfaceSource


IssueCode = Literal[
    "door_swing_blocked",
    "walkway_narrow",
    "object_overlaps_wall",
    "object_overlap",
    "object_outside_room",
    "window_blocked",
    "structural_wall_edited",
    "structural_wall_removed",
    "room_seed_outside",
    "room_seed_shared",
    "anchor_wall_missing",
    "anchor_room_missing",
    "anchor_off_wall",
    "opening_off_wall",
    "material_missing",
    "style_missing",
    "light_above_ceiling",
]


class Issue(Model):
    code: IssueCode
    severity: Literal["warning", "error"] = "warning"
    message: str
    ids: list[str] = Field(description="Walls, openings, rooms or objects involved.")
    at: Point2 | None = Field(description="Where to show it on the plan.")


class ResolvedScene(Model):
    scene: Scene
    rooms: list[DerivedRoom]
    poses: dict[str, Pose] = Field(
        description="Object id -> pose; missing if unresolvable."
    )
    walls: list[WallGeometry]
    plan_outline: list[Shape] = Field(description="Union of all wall outlines.")
    openings: list[OpeningGeometry]
    meshes: list[WallMesh]
    surfaces: dict[str, ResolvedSurface] = Field(
        default_factory=dict,
        description="Surface key -> role and material: wall:<id>:a|b (a: left of a->b), "
        "floor|ceiling|skirting:<room>, door_frame:<opening>, object:<id>:body.",
    )
    materials: dict[str, Material] = Field(
        default_factory=dict, description="Every material the surfaces use."
    )
    builtins: dict[str, ResolvedBuiltIn] = Field(
        default_factory=dict, description="Built-in run id -> its placed modules."
    )
    lights: dict[str, ResolvedLight] = Field(
        default_factory=dict,
        description="Light id -> where it is; none for unplaceable ones.",
    )
    warnings: list[Issue]
