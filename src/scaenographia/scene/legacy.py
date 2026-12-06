"""Legacy scene graph (stored room polygons, objects with raw poses), still used by the API,
scene store, worker stages, placement solver, registration and the web editor.

TODO: superseded by scene/models.py + design/ (op log, derived rooms, anchors); retire once
those callers move to resolve(base, ops).

Units are metres. Plan coordinates are (x, y) with z up; the viewer maps plan (x, y) to
three.js (x, z).
"""

import math
from collections import Counter
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from shapely.geometry import Polygon
from shapely.ops import unary_union

from scaenographia.scene import models

Point2 = tuple[float, float]
Point3 = tuple[float, float, float]
Positive = Annotated[float, Field(gt=0)]
Row4 = Annotated[list[float], Field(min_length=4, max_length=4)]

EPS = 1e-9


class Model(BaseModel):
    # Defaults are always serialized, so mark them required in the exported schema.
    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )


class Wall(Model):
    id: str
    a: Point2
    b: Point2
    thickness: Positive
    height: Positive

    @property
    def length(self) -> float:
        return math.dist(self.a, self.b)

    @model_validator(mode="after")
    def _non_zero_length(self) -> "Wall":
        if self.length <= EPS:
            raise ValueError(f"wall {self.id} has zero length")
        return self


class Opening(Model):
    id: str
    wall_id: str
    type: Literal["door", "window"]
    offset: Annotated[
        float,
        Field(ge=0, description="Distance from wall.a to the opening's near edge."),
    ]
    width: Positive
    height: Positive
    sill: Annotated[
        float,
        Field(ge=0, description="Height of the opening's bottom above the floor."),
    ] = 0.0


class Room(Model):
    id: str
    label: str
    polygon: Annotated[list[Point2], Field(min_length=3)]

    @field_validator("polygon")
    @classmethod
    def _valid_polygon(cls, polygon: list[Point2]) -> list[Point2]:
        shape = Polygon(polygon)
        if not shape.is_valid or shape.area <= EPS:
            raise ValueError(
                "room polygon is not a valid simple polygon with non-zero area"
            )
        return polygon


class Capture(Model):
    T_video_to_plan: Annotated[list[Row4], Field(min_length=4, max_length=4)]
    trajectory: list[Point3] = Field(
        default_factory=list, description="Camera path as [x, y, t]."
    )
    frame_index: list[int] = Field(
        default_factory=list, description="Video frame for each trajectory point."
    )

    @model_validator(mode="after")
    def _check(self) -> "Capture":
        if self.T_video_to_plan[3] != [0.0, 0.0, 0.0, 1.0]:
            raise ValueError("T_video_to_plan last row must be [0, 0, 0, 1]")
        if len(self.frame_index) != len(self.trajectory):
            raise ValueError("frame_index must have one entry per trajectory point")
        return self


class SceneObject(Model):
    id: str
    category: str
    asset: str | None = None
    room_id: str | None = None
    pos: Point3
    yaw_deg: float = 0.0
    bbox: tuple[Positive, Positive, Positive] = Field(
        description="Box size (dx, dy, dz) in metres."
    )
    source: Literal["plan", "video", "prompt"]


class Scene(Model):
    units: Literal["m"] = "m"
    walls: list[Wall] = Field(default_factory=list)
    openings: list[Opening] = Field(default_factory=list)
    rooms: list[Room] = Field(default_factory=list)
    capture: Capture | None = None
    objects: list[SceneObject] = Field(default_factory=list)
    version: int = 1

    @model_validator(mode="after")
    def _check_references(self) -> "Scene":
        ids = [
            x.id
            for group in (self.walls, self.openings, self.rooms, self.objects)
            for x in group
        ]
        dupes = sorted(i for i, n in Counter(ids).items() if n > 1)
        if dupes:
            raise ValueError(f"duplicate ids: {dupes}")

        walls = {w.id: w for w in self.walls}
        for o in self.openings:
            wall = walls.get(o.wall_id)
            if wall is None:
                raise ValueError(f"opening {o.id} references unknown wall {o.wall_id}")
            if o.offset + o.width > wall.length + EPS:
                raise ValueError(
                    f"opening {o.id} (offset {o.offset} + width {o.width}) exceeds wall {wall.id} length {wall.length:.3f}"
                )
            if o.sill + o.height > wall.height + EPS:
                raise ValueError(
                    f"opening {o.id} (sill + height) exceeds wall {wall.id} height {wall.height}"
                )

        rooms = {r.id for r in self.rooms}
        for obj in self.objects:
            if obj.room_id is not None and obj.room_id not in rooms:
                raise ValueError(
                    f"object {obj.id} references unknown room {obj.room_id}"
                )
        return self


class Project(Model):
    id: str
    name: str
    scene: Scene = Field(default_factory=Scene)


# Room labels -> room types for to_design(); first match wins.
_ROOM_WORDS = [
    ("living", "living"), ("lounge", "living"), ("dining", "dining"), ("kitchen", "kitchen"),
    ("bed", "bedroom"), ("bath", "bathroom"), ("shower", "bathroom"), ("toilet", "toilet"),
    ("wc", "toilet"), ("study", "study"), ("office", "study"), ("entry", "entry"),
    ("hall", "corridor"), ("corridor", "corridor"), ("laundry", "laundry"),
    ("balcony", "balcony"), ("storage", "storage"), ("closet", "storage"),
]  # fmt: skip


def to_design(scene: Scene) -> models.Scene:
    """The plan part of a legacy scene (walls, openings, rooms) as a design-model base scene.
    Room polygons become seed points; walls on the outline of all rooms become exterior.
    Objects and the video capture are left out: re-place objects in the new editor."""
    outline = unary_union([Polygon(r.polygon) for r in scene.rooms]).boundary
    walls = [
        models.Wall(
            id=w.id, a=w.a, b=w.b, thickness=w.thickness, height=w.height,
            kind="exterior"
            if scene.rooms
            and outline.distance(Polygon([w.a, w.b, w.b]).centroid) <= w.thickness
            else "partition",
        )
        for w in scene.walls
    ]  # fmt: skip
    rooms = []
    for r in scene.rooms:
        seed = Polygon(r.polygon).representative_point()
        label = r.label.lower()
        kind = next((t for word, t in _ROOM_WORDS if word in label), "other")
        rooms.append(
            models.Room(id=r.id, label=r.label, type=kind, seed=(seed.x, seed.y))
        )
    openings = [models.Opening.model_validate(o.model_dump()) for o in scene.openings]
    return models.Scene(walls=walls, openings=openings, rooms=rooms)
