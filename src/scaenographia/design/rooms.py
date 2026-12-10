"""Derived rooms: polygonize the wall centrelines, then match faces to room seed points.

Half walls do not split rooms; boundaries (unbuilt lines) do. A face no seed lands in becomes an "other" room with an id of
its own; a seed that lands in no face, or in a face another seed already took, is flagged.
"""

from shapely import LineString, Point, Polygon
from shapely.ops import polygonize, unary_union

from scaenographia.geometry.joins import SNAP, Graph, build_graph, project
from scaenographia.geometry.walls import to_shape
from scaenographia.scene.models import Point2, Scene
from scaenographia.scene.resolved import DerivedRoom, Issue

DIVIDERS = ("exterior", "structural", "partition", "glass", "boundary")


def faces(scene: Scene, g: Graph) -> list[Polygon]:
    walls = [w for w in scene.walls if w.kind in DIVIDERS]
    # Split each wall at the tees butting into it, at the exact point the tee was snapped to,
    # so the noded graph closes there; crossings are noded by unary_union.
    tees: dict[str, list[Point2]] = {}
    for e, host in g.tees.items():
        if any(w.id == e.wall_id for w in walls):
            tees.setdefault(host, []).append(g.points[e])
    lines: list[LineString] = []
    for w in walls:
        a, b = g.segment(w.id)
        if a == b:
            continue
        cuts = sorted(tees.get(w.id, []), key=lambda p: project(p, a, b)[0])
        lines.append(LineString([a, *cuts, b]))
    found = [p for p in polygonize(unary_union(lines)) if p.area > SNAP * SNAP]
    return sorted(found, key=lambda p: (round(p.bounds[0], 3), round(p.bounds[1], 3)))


def _walls_of(face: Polygon, scene: Scene) -> list[str]:
    """Walls running along the face's boundary, or standing inside it (half walls)."""
    edge = face.boundary
    out = []
    for w in scene.walls:
        line = LineString([w.a, w.b])
        along = edge.intersection(line.buffer(SNAP)).length > SNAP * 2
        if along or face.contains(line.interpolate(0.5, normalized=True)):
            out.append(w.id)
    return out


def derive_rooms(
    scene: Scene, g: Graph | None = None
) -> tuple[list[DerivedRoom], list[Issue]]:
    g = g or build_graph(scene.walls)
    found = faces(scene, g)
    owner: dict[int, str] = {}
    rooms: list[DerivedRoom] = []
    issues: list[Issue] = []
    for r in scene.rooms:
        hit = next((i for i, f in enumerate(found) if f.covers(Point(r.seed))), None)
        if hit is None:
            issues.append(
                Issue(
                    code="room_seed_outside",
                    message=f"room {r.label!r} is not enclosed by walls",
                    ids=[r.id],
                    at=r.seed,
                )
            )
        elif hit in owner:
            issues.append(
                Issue(
                    code="room_seed_shared",
                    message=f"room {r.label!r} shares its space with room {owner[hit]!r}",
                    ids=[r.id, owner[hit]],
                    at=r.seed,
                )
            )
            hit = None
        else:
            owner[hit] = r.id
        face = found[hit] if hit is not None else None
        rooms.append(
            DerivedRoom(
                id=r.id,
                label=r.label,
                type=r.type,
                seed=r.seed,
                polygon=to_shape(face) if face is not None else None,
                area=round(face.area, 6) if face is not None else 0.0,
                wall_ids=_walls_of(face, scene) if face is not None else [],
                auto=False,
            )
        )
    for i, f in enumerate(found):
        if i in owner:
            continue
        p = f.representative_point()
        rooms.append(
            DerivedRoom(
                id=f"auto-{i}",
                label="Room",
                type="other",
                seed=(round(p.x, 6), round(p.y, 6)),
                polygon=to_shape(f),
                area=round(f.area, 6),
                wall_ids=_walls_of(f, scene),
                auto=True,
            )
        )
    return rooms, issues
