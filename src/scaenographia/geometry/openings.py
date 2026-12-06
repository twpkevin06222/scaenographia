"""Opening jambs and door swings on the plan."""

import math

from shapely import Polygon

from scaenographia.scene.models import Opening, Point2, Wall
from scaenographia.scene.resolved import OpeningGeometry, Swing

HINGED = ("door",)


def opening_geometry(o: Opening, wall: Wall) -> OpeningGeometry:
    (ax, ay), (bx, by) = wall.a, wall.b
    ux, uy = (bx - ax) / wall.length, (by - ay) / wall.length
    j0 = (ax + ux * o.offset, ay + uy * o.offset)
    j1 = (ax + ux * (o.offset + o.width), ay + uy * (o.offset + o.width))
    swing = None
    if o.type in HINGED:
        sx, sy = (
            (-uy, ux) if o.opens == "in" else (uy, -ux)
        )  # side the leaf swings into
        # Facing the wall from that side you look along -s; your left is (sy, -sx).
        left_is_b = sy * ux - sx * uy > 0
        hinge, other = (j1, j0) if left_is_b == (o.hinge_side == "left") else (j0, j1)
        closed = math.degrees(math.atan2(other[1] - hinge[1], other[0] - hinge[0]))
        opened = math.degrees(math.atan2(sy, sx))
        cx, cy = other[0] - hinge[0], other[1] - hinge[1]
        start, end = (closed, opened) if cx * sy - cy * sx > 0 else (opened, closed)
        swing = Swing(
            hinge=hinge, radius=o.width, start_deg=start % 360, end_deg=end % 360
        )
    return OpeningGeometry(opening_id=o.id, wall_id=wall.id, a=j0, b=j1, swing=swing)


def swing_polygon(s: Swing, steps: int = 16) -> Polygon:
    span = (s.end_deg - s.start_deg) % 360
    arc: list[Point2] = [
        (
            s.hinge[0]
            + s.radius * math.cos(math.radians(s.start_deg + span * i / steps)),
            s.hinge[1]
            + s.radius * math.sin(math.radians(s.start_deg + span * i / steps)),
        )
        for i in range(steps + 1)
    ]
    return Polygon([s.hinge, *arc])
