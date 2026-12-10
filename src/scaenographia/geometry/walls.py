"""Wall plan outlines with clean joins, and the openings cut out of them.

Each wall is a band of its thickness around its centreline. Where ends meet at a node, every
band is cut along the lines through the node to where its edges cross its angular neighbours'
edges, so the pieces tile the corner (L, Y, X) without overlap. An end that butts into another
wall's side (T) stops at that wall's face.
"""

import math
from collections.abc import Iterable, Sequence

from shapely import Polygon
from shapely.geometry.base import BaseGeometry
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

from scaenographia.geometry.joins import End, Graph, build_graph
from scaenographia.scene.models import Opening, Point2, Scene, Wall
from scaenographia.scene.resolved import Shape, WallGeometry

Vec = tuple[float, float]
MITER_LIMIT = 4.0  # a miter point further than this many thicknesses out is squared off
CUT_MARGIN = 0.01  # openings cut a little past both wall faces


def _add(p: Point2, v: Vec, s: float = 1.0) -> Point2:
    return (p[0] + v[0] * s, p[1] + v[1] * s)


def _unit(a: Point2, b: Point2) -> Vec:
    d = math.dist(a, b)
    return ((b[0] - a[0]) / d, (b[1] - a[1]) / d)


def _left(v: Vec) -> Vec:
    return (-v[1], v[0])


def _cross(a: Vec, b: Vec) -> float:
    return a[0] * b[1] - a[1] * b[0]


def _intersect(p: Point2, d: Vec, q: Point2, e: Vec) -> Point2 | None:
    """Crossing of lines p + s*d and q + t*e; None if parallel."""
    den = _cross(d, e)
    if abs(den) < 1e-9:
        return None
    s = _cross((q[0] - p[0], q[1] - p[1]), e) / den
    return _add(p, d, s)


def _end_points(walls: dict[str, Wall], g: Graph, e: End) -> list[Point2]:
    """Outline points across one wall end, from its right edge to its left (seen along the
    wall, looking away from this end)."""
    wall = walls[e.wall_id]
    n, far = g.points[e], g.points[End(e.wall_id, 1 - e.end)]
    d = _unit(n, far)
    nl, t = _left(d), wall.thickness / 2
    right, left = _add(n, nl, -t), _add(n, nl, t)

    def capped(p: Point2 | None, square: Point2) -> Point2:
        limit = MITER_LIMIT * wall.thickness
        return p if p is not None and math.dist(p, n) <= limit else square

    host = g.tees.get(e)
    if host is not None:
        ha, hb = g.segment(host)
        hu = _unit(ha, hb)
        hn = _left(hu)
        side = 1.0 if hn[0] * d[0] + hn[1] * d[1] > 0 else -1.0
        face = _add(ha, hn, side * walls[host].thickness / 2)
        return [
            capped(_intersect(right, d, face, hu), right),
            capped(_intersect(left, d, face, hu), left),
        ]

    others = [o for o in g.at_node(e) if o != e]
    if not others:
        return [right, left]

    def angle(o: End) -> float:
        od = _unit(g.points[o], g.points[End(o.wall_id, 1 - o.end)])
        return math.atan2(od[1], od[0])

    def edge(o: End, sign: float) -> tuple[Point2, Vec]:
        od = _unit(g.points[o], g.points[End(o.wall_id, 1 - o.end)])
        return _add(n, _left(od), sign * walls[o.wall_id].thickness / 2), od

    a0 = angle(e)
    ccw = min(others, key=lambda o: (angle(o) - a0) % math.tau)
    cw = min(others, key=lambda o: (a0 - angle(o)) % math.tau)
    return [
        capped(_intersect(right, d, *edge(cw, 1.0)), right),
        n,
        capped(_intersect(left, d, *edge(ccw, -1.0)), left),
    ]


def polygons(geom: BaseGeometry) -> list[Polygon]:
    if isinstance(geom, Polygon):
        return [geom] if not geom.is_empty else []
    return [p for part in getattr(geom, "geoms", []) for p in polygons(part)]


def _ring(coords: Iterable[Sequence[float]]) -> list[Point2]:
    return [(round(c[0], 6), round(c[1], 6)) for c in coords][:-1]


def to_shape(poly: Polygon) -> Shape:
    poly = orient(poly, 1.0)
    return Shape(
        exterior=_ring(poly.exterior.coords),
        holes=[_ring(h.coords) for h in poly.interiors],
    )


def from_shape(shape: Shape) -> Polygon:
    return Polygon(shape.exterior, shape.holes)


def opening_rect(wall: Wall, o: Opening, margin: float = CUT_MARGIN) -> Polygon:
    u = _unit(wall.a, wall.b)
    n, t = _left(u), wall.thickness / 2 + margin
    p0, p1 = _add(wall.a, u, o.offset), _add(wall.a, u, o.offset + o.width)
    return Polygon([_add(p0, n, -t), _add(p1, n, -t), _add(p1, n, t), _add(p0, n, t)])


def footprints(scene: Scene) -> dict[str, Polygon]:
    """Each built wall's plan outline with its joins, before openings. Boundaries are not
    built: no outline, no mesh, and they do not change how the built walls join."""
    built = [w for w in scene.walls if w.kind != "boundary"]
    g = build_graph(built)
    walls = {w.id: w for w in built}
    out: dict[str, Polygon] = {}
    for w in built:
        a, b = g.segment(w.id)
        if math.dist(a, b) <= 1e-9:  # shorter than the snapping tolerance
            continue
        ring = _end_points(walls, g, End(w.id, 0)) + _end_points(walls, g, End(w.id, 1))
        poly = Polygon(ring)
        if not poly.is_valid:
            poly = max(
                polygons(poly.buffer(0)), key=lambda p: p.area, default=Polygon()
            )
        if not poly.is_empty:
            out[w.id] = orient(poly, 1.0)
    return out


def wall_geometry(
    scene: Scene, feet: dict[str, Polygon]
) -> tuple[list[WallGeometry], list[Shape]]:
    """Per-wall footprint and cut outline, and the union of all outlines."""
    walls = {w.id: w for w in scene.walls}
    cuts: dict[str, list[Polygon]] = {}
    for o in scene.openings:
        cuts.setdefault(o.wall_id, []).append(opening_rect(walls[o.wall_id], o))
    out: list[WallGeometry] = []
    pieces: list[Polygon] = []
    for wall_id, foot in feet.items():
        cut = (
            polygons(foot.difference(unary_union(cuts[wall_id])))
            if wall_id in cuts
            else [foot]
        )
        pieces += cut
        out.append(
            WallGeometry(
                wall_id=wall_id,
                footprint=to_shape(foot),
                outline=[to_shape(p) for p in cut],
            )
        )
    # Snap away float slivers between pieces so the union has no hairline seams.
    merged = unary_union([p.buffer(1e-7, join_style="mitre") for p in pieces])
    outline = [to_shape(p.buffer(-1e-7, join_style="mitre")) for p in polygons(merged)]
    return out, outline
