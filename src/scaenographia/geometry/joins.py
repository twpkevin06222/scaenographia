"""Wall graph: which wall ends meet at a node, and which end butts into another wall's side.

Ends within the snapping tolerance share one node point. An end that meets no other end but
lies on another wall's span is a tee: it is snapped onto that wall's centreline.
"""

import math
from dataclasses import dataclass, field
from typing import NamedTuple

from scaenographia.scene.models import Point2, Wall

SNAP = 0.02  # metres


class End(NamedTuple):
    wall_id: str
    end: int  # 0 = wall.a, 1 = wall.b


@dataclass
class Graph:
    points: dict[End, Point2] = field(default_factory=dict)  # snapped end points
    nodes: list[list[End]] = field(default_factory=list)  # ends sharing a point
    tees: dict[End, str] = field(default_factory=dict)  # end -> wall it butts into

    def at_node(self, e: End) -> list[End]:
        return next(n for n in self.nodes if e in n)

    def segment(self, wall_id: str) -> tuple[Point2, Point2]:
        return self.points[End(wall_id, 0)], self.points[End(wall_id, 1)]


def project(p: Point2, a: Point2, b: Point2) -> tuple[float, Point2, float]:
    """(distance along a->b, foot point, distance off the line) of p's projection."""
    length = math.dist(a, b)
    ux, uy = (b[0] - a[0]) / length, (b[1] - a[1]) / length
    t = (p[0] - a[0]) * ux + (p[1] - a[1]) * uy
    foot = (a[0] + ux * t, a[1] + uy * t)
    return t, foot, math.dist(p, foot)


def build_graph(walls: list[Wall], tol: float = SNAP) -> Graph:
    g = Graph()
    kinds = {w.id: w.kind for w in walls}
    centres: list[Point2] = []
    for w in walls:
        for i, p in enumerate((w.a, w.b)):
            e = End(w.id, i)
            k = next((k for k, c in enumerate(centres) if math.dist(c, p) <= tol), None)
            if k is None:
                centres.append(p)
                g.nodes.append([e])
            else:
                g.nodes[k].append(e)
            g.points[e] = centres[k if k is not None else -1]

    for node in g.nodes:
        if len(node) != 1:
            continue
        (e,) = node
        p = g.points[e]
        # A boundary drawn to a wall's face (not its centreline) still closes the room: it
        # has no outline, so joining it inside the wall's body changes no geometry.
        loose = kinds[e.wall_id] == "boundary"
        best: tuple[float, str, Point2] | None = None
        for w in walls:
            if w.id == e.wall_id:
                continue
            a, b = g.segment(w.id)
            if math.dist(a, b) <= tol:  # collapsed onto one node
                continue
            t, foot, off = project(p, a, b)
            if (
                off <= tol + (w.thickness / 2 if loose else 0.0)
                and tol < t < math.dist(a, b) - tol
                and (best is None or off < best[0])
            ):
                best = (off, w.id, foot)
        if best is not None:
            g.tees[e] = best[1]
            g.points[e] = best[2]
    return g
