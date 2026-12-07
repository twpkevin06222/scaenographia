"""Spatial prompts: a region drawn on the plan (or the current selection), text and reference
images. The region supplies the location; the LLM only chooses what to do there."""

import math
from typing import Annotated, Literal

from pydantic import Field, model_validator
from shapely import LineString, Point, Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from scaenographia.design.anchors import footprint
from scaenographia.geometry.walls import from_shape
from scaenographia.scene.models import Model, Point2
from scaenographia.scene.resolved import ResolvedScene

RegionKind = Literal["box", "lasso", "line", "point"]
_COUNTS: dict[str, tuple[int, int]] = {
    "box": (2, 2),
    "lasso": (3, 10_000),
    "line": (2, 10_000),
    "point": (1, 1),
}


class Region(Model):
    kind: RegionKind
    points: Annotated[
        list[Point2],
        Field(
            description="Plan metres. box: two opposite corners; lasso: the outline; "
            "line: the polyline, in drawing order; point: one point."
        ),
    ]

    @model_validator(mode="after")
    def _count(self) -> "Region":
        lo, hi = _COUNTS[self.kind]
        if not lo <= len(self.points) <= hi:
            raise ValueError(f"a {self.kind} region needs {lo}..{hi} points")
        return self

    def geometry(self) -> BaseGeometry:
        p = self.points
        if self.kind == "box":
            (x0, y0), (x1, y1) = p
            return box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
        if self.kind == "lasso":
            return Polygon(p).buffer(0)  # a self-crossing lasso becomes a valid polygon
        if self.kind == "line":
            return LineString(p)
        return Point(p[0])


class SpatialPrompt(Model):
    variant_id: str
    region: Region | None = Field(
        None, description="None: the selected items are the region."
    )
    text: Annotated[str, Field(min_length=1, max_length=2000)]
    reference_image_ids: list[str] = Field(default_factory=list)
    selected_ids: list[str] = Field(default_factory=list)


SURFACE_KINDS = (
    "wall",
    "floor",
    "ceiling",
    "skirting",
    "door_frame",
    "object",
    "builtin",
)


def surface_target(key: str) -> str:
    """The wall, room, opening or object a surface key names ("wall:w1:a" -> "w1"); any other
    id unchanged."""
    kind, _, rest = key.partition(":")
    return rest.split(":", 1)[0] if kind in SURFACE_KINDS and rest else key


def selection_region(r: ResolvedScene, ids: list[str]) -> Region:
    """The region a selection stands for: a wall or opening is its line, anything else the
    oriented box around the selected shapes."""
    ids = [surface_target(i) for i in ids]
    walls = {w.id: w for w in r.scene.walls}
    openings = {o.opening_id: o for o in r.openings}
    if len(ids) == 1 and ids[0] in walls:
        w = walls[ids[0]]
        return Region(kind="line", points=[w.a, w.b])
    if len(ids) == 1 and ids[0] in openings:
        o = openings[ids[0]]
        return Region(kind="line", points=[o.a, o.b])
    shapes: list[BaseGeometry] = []
    objects = {o.id: o for o in r.scene.objects}
    rooms = {x.id: x for x in r.rooms}
    for i in ids:
        if i in walls:
            shapes.append(LineString([walls[i].a, walls[i].b]))
        elif i in openings:
            shapes.append(LineString([openings[i].a, openings[i].b]))
        elif i in objects and i in r.poses:
            shapes.append(footprint(r.poses[i], objects[i].dims))
        elif i in rooms and (poly := rooms[i].polygon) is not None:
            shapes.append(from_shape(poly))
    if not shapes:
        raise ValueError("draw a region or select something first")
    rect = unary_union(shapes).minimum_rotated_rectangle
    if not isinstance(rect, Polygon) or rect.area < 1e-6:
        raise ValueError("the selection has no area; draw a region instead")
    return Region(kind="lasso", points=[(x, y) for x, y in rect.exterior.coords[:-1]])


def describe_size(g: BaseGeometry) -> str:
    if isinstance(g, Point):
        return f"a point at ({g.x:.2f}, {g.y:.2f})"
    if isinstance(g, LineString):
        return f"a line {g.length:.2f} m long"
    rect = g.minimum_rotated_rectangle
    xy = list(rect.exterior.coords) if isinstance(rect, Polygon) else []
    sides = sorted(math.dist(xy[i], xy[i + 1]) for i in range(2)) if xy else [0, 0]
    return f"an area of {g.area:.2f} m², about {sides[1]:.2f} x {sides[0]:.2f} m"
