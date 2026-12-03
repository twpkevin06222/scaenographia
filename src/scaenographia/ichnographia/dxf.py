"""Scene -> DXF ground plan in metres.

Walls and openings are drawn as closed footprint outlines (centreline +/- half thickness);
rooms as closed polylines with their label at the centroid.
"""

import math
from pathlib import Path

import ezdxf
from ezdxf import units
from shapely.geometry import Polygon

from scaenographia.scene.models import Point2, Scene, Wall

LAYERS = {"WALLS": 7, "DOORS": 1, "WINDOWS": 5, "ROOMS": 3}  # name -> ACI colour


def _footprint(wall: Wall, start: float, end: float) -> list[Point2]:
    """Rectangle covering the wall between distances start..end along it from wall.a."""
    (ax, ay), (bx, by) = wall.a, wall.b
    ux, uy = (bx - ax) / wall.length, (by - ay) / wall.length
    nx, ny = -uy * wall.thickness / 2, ux * wall.thickness / 2
    p0 = (ax + ux * start, ay + uy * start)
    p1 = (ax + ux * end, ay + uy * end)
    return [
        (p0[0] + nx, p0[1] + ny),
        (p1[0] + nx, p1[1] + ny),
        (p1[0] - nx, p1[1] - ny),
        (p0[0] - nx, p0[1] - ny),
    ]


def scene_to_dxf(scene: Scene, path: str | Path) -> None:
    doc = ezdxf.new("R2010", setup=True)
    doc.units = units.M
    doc.header["$MEASUREMENT"] = 1  # metric
    for name, colour in LAYERS.items():
        doc.layers.add(name, color=colour)
    msp = doc.modelspace()

    walls = {w.id: w for w in scene.walls}
    for wall in scene.walls:
        msp.add_lwpolyline(
            _footprint(wall, 0, wall.length), close=True, dxfattribs={"layer": "WALLS"}
        )
    for o in scene.openings:
        layer = "DOORS" if o.type == "door" else "WINDOWS"
        outline = _footprint(walls[o.wall_id], o.offset, o.offset + o.width)
        msp.add_lwpolyline(outline, close=True, dxfattribs={"layer": layer})
    for room in scene.rooms:
        msp.add_lwpolyline(room.polygon, close=True, dxfattribs={"layer": "ROOMS"})
        c = Polygon(room.polygon).representative_point()
        height = min(0.25, math.sqrt(Polygon(room.polygon).area) / 10)
        msp.add_text(
            room.label, height=height, dxfattribs={"layer": "ROOMS"}
        ).set_placement((c.x, c.y), align=ezdxf.enums.TextEntityAlignment.MIDDLE_CENTER)
    doc.saveas(path)
