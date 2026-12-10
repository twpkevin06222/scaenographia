"""Tidy a drafted plan's walls: extend wall ends that stop just short of another wall, drop
dangling stubs, and merge collinear pieces, so the rooms close.

Ends only ever move along their own wall's line, so a wall's direction never changes and walls
butting into it stay on it. The result is one TidyWalls op holding the new walls, so a single
undo takes the whole clean-up back. Ends it cannot close are returned for the user to fix.
"""

import json
import math

from scaenographia.design.ops import TidyWalls
from scaenographia.geometry.joins import SNAP, End, Graph, build_graph, project
from scaenographia.scene.models import Model, Point2, Scene, Wall

REACH = 0.25  # metres an end may move: about a wall's thickness
STUB = 0.1  # dangling pieces shorter than this are dropped
PARALLEL = 0.2  # |sin| of the angle below which two walls count as parallel
COLLINEAR = 0.03  # metres off the line for parallel pieces to count as one wall
NEAR_MISS = (
    0.5  # free ends further than this from any wall are taken as meant (a half wall)
)


class Unresolved(Model):
    """A wall end tidying left open: within NEAR_MISS of another wall, so likely meant to meet it."""

    wall_id: str
    at: Point2
    gap: float  # metres to the nearest other wall


class Tidied(Model):
    op: TidyWalls | None  # None: nothing to tidy
    unresolved: list[Unresolved]


def _unit(a: Point2, b: Point2) -> Point2:
    d = math.dist(a, b)
    return ((b[0] - a[0]) / d, (b[1] - a[1]) / d)


def _cross(u: Point2, v: Point2) -> float:
    return u[0] * v[1] - u[1] * v[0]


def _free(g: Graph, e: End) -> bool:
    return len(g.at_node(e)) == 1 and e not in g.tees


def _ends(w: Wall) -> list[tuple[End, Point2, Point2]]:
    """(end, its point, outward direction) for both ends."""
    return [(End(w.id, 0), w.a, _unit(w.b, w.a)), (End(w.id, 1), w.b, _unit(w.a, w.b))]


def _set(walls: dict[str, Wall], e: End, p: Point2) -> None:
    w = walls[e.wall_id]
    walls[e.wall_id] = w.model_copy(update={"a": p} if e.end == 0 else {"b": p})


def _best_fix(walls: dict[str, Wall], g: Graph) -> list[tuple[End, Point2]] | None:
    """The shortest extension (or overshoot trim) that closes a free end, as the end moves it
    needs."""
    best: tuple[float, list[tuple[End, Point2]]] | None = None
    for w in walls.values():
        for e, p, d in _ends(w):
            if not _free(g, e):
                continue
            for o in walls.values():
                if o.id == w.id:
                    continue
                s, t = o.a, o.b
                u = _unit(s, t)
                den = _cross(d, u)
                if abs(den) > PARALLEL:  # crossing lines: extend to where they meet
                    along = _cross((s[0] - p[0], s[1] - p[1]), u) / den
                    x = (p[0] + d[0] * along, p[1] + d[1] * along)
                    k = project(x, s, t)[0]
                    if (
                        not 0 < abs(along) <= REACH
                        or not -REACH <= k <= o.length + REACH
                    ):
                        continue
                    if (
                        w.length + along < STUB
                    ):  # trimming an overshoot would leave a stub
                        continue
                    along = abs(along)
                    moves = [(e, x)]
                    if (
                        not SNAP < k < o.length - SNAP
                    ):  # past or at o's end: that end moves too
                        oe, at = (
                            (End(o.id, 0), s) if k < o.length / 2 else (End(o.id, 1), t)
                        )
                        if math.dist(at, x) <= SNAP:  # already there: meet it
                            moves = [(e, at)]
                        elif _free(g, oe):
                            moves.append((oe, x))
                        else:
                            continue
                else:  # parallel: join a collinear piece's near end
                    near = min(
                        (End(o.id, 0), s),
                        (End(o.id, 1), t),
                        key=lambda c: math.dist(c[1], p),
                    )
                    along, foot, off = project(near[1], p, (p[0] + d[0], p[1] + d[1]))
                    if (
                        off > COLLINEAR
                        or not 0 < along <= REACH
                        or not _free(g, near[0])
                    ):
                        continue
                    moves = [(e, foot), (near[0], foot)]
                if best is None or along < best[0]:
                    best = (along, moves)
    return best[1] if best else None


def _referenced(s: Scene, wall_id: str) -> bool:
    """Anything besides walls naming the wall: openings, anchors, surface styles."""
    rest = s.model_dump(mode="json", exclude={"walls"})
    return f'"{wall_id}' in json.dumps(rest)


def _merge(s: Scene, walls: dict[str, Wall]) -> list[str]:
    """Absorb unreferenced collinear pieces meeting at a two-wall node into their neighbour."""
    removed: list[str] = []
    changed = True
    while changed:
        changed = False
        g = build_graph(list(walls.values()))
        for node in g.nodes:
            if len(node) != 2:
                continue
            (e1, e2) = node
            w1, w2 = walls[e1.wall_id], walls[e2.wall_id]
            # Thickness may differ: the vectorizer reads a short piece's thickness badly.
            if (w1.kind, w1.height) != (w2.kind, w2.height):
                continue
            if abs(_cross(_unit(w1.a, w1.b), _unit(w2.a, w2.b))) > 0.03:
                continue
            # the unreferenced piece goes; its neighbour grows over it, keeping its thickness, so
            # when either may go the longer (better measured) one stays
            r1, r2 = _referenced(s, w1.id), _referenced(s, w2.id)
            keep_first = r1 if r1 != r2 else w1.length >= w2.length
            host, gone, he, ge = (w1, w2, e1, e2) if keep_first else (w2, w1, e2, e1)
            if _referenced(s, gone.id):
                continue
            far = gone.a if ge.end == 1 else gone.b
            walls[host.id] = host.model_copy(
                update={"a": far} if he.end == 0 else {"b": far}
            )
            del walls[gone.id]
            removed.append(gone.id)
            changed = True
            break
    return removed


def _shadowed(w: Wall, walls: dict[str, Wall]) -> bool:
    """w runs alongside a longer wall, their bodies overlapping: a duplicate centreline."""
    for o in walls.values():
        if (
            o.id == w.id
            or o.length <= w.length
            or abs(_cross(_unit(w.a, w.b), _unit(o.a, o.b))) > 0.03
        ):
            continue
        ta, _, da = project(w.a, o.a, o.b)
        tb, _, db = project(w.b, o.a, o.b)
        if (
            max(da, db) <= (w.thickness + o.thickness) / 2
            and min(ta, tb) >= -SNAP
            and max(ta, tb) <= o.length + SNAP
        ):
            return True
    return False


def tidy(s: Scene) -> Tidied:
    walls = {w.id: w for w in s.walls}
    removed: list[str] = []
    while True:
        for _ in range(4 * len(walls)):
            moves = _best_fix(walls, build_graph(list(walls.values())))
            if moves is None:
                break
            for e, p in moves:
                _set(walls, e, p)
        g = build_graph(list(walls.values()))
        drop = [
            w.id
            for w in walls.values()
            if not _referenced(s, w.id)
            and (
                (w.length < STUB and any(_free(g, e) for e, _, _ in _ends(w)))
                or _shadowed(w, walls)  # a duplicate goes even when joined at both ends
            )
        ]
        if not drop:
            break
        for i in drop:
            del walls[i]
        removed += drop
    removed += _merge(s, walls)

    g = build_graph(list(walls.values()))
    unresolved: list[Unresolved] = []
    for w in walls.values():
        for e, p, _ in _ends(w):
            if not _free(g, e):
                continue
            gap = min(
                (
                    project(p, o.a, o.b)[2]
                    if 0 <= project(p, o.a, o.b)[0] <= o.length
                    else min(math.dist(p, o.a), math.dist(p, o.b))
                )
                for o in walls.values()
                if o.id != w.id
            )
            if gap <= NEAR_MISS:
                unresolved.append(Unresolved(wall_id=w.id, at=p, gap=round(gap, 3)))

    old = {w.id: w for w in s.walls}
    moved = [w for i, w in walls.items() if w != old[i]]
    op = TidyWalls(walls=moved, removed=removed) if moved or removed else None
    return Tidied(op=op, unresolved=unresolved)
