"""Zone furnishing: a deterministic constraint solver over a room program, kept inside the region.

1. Candidates: poses with the back against each wall face the region reaches, and a grid of
   free poses on the room's axes.
2. Hard constraints filter them: inside the region, clear of walls, other furniture, built-ins,
   door swings and landings, windows (for tall pieces), and every clearance around a piece.
3. Soft constraints score them: the program's relations (against_wall, facing, centred_on,
   beside, near) and a walkable path from a door to every piece.
4. Greedy placement in dependency order, then local search with a fixed seed.
The result is ops, the soft constraints it gave up, or a SolveError saying why not.
"""

import hashlib
import itertools
import math
import random
from dataclasses import dataclass, field

from shapely import LineString, Point, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import nearest_points, unary_union

from scaenographia.design.anchors import footprint, room_anchor
from scaenographia.design.ops import Op, PlaceObject
from scaenographia.fixtures.programs import Item, Program, Relation
from scaenographia.geometry.builtins import floor_footprint
from scaenographia.geometry.openings import swing_polygon
from scaenographia.geometry.walls import from_shape, opening_rect, polygons
from scaenographia.objects.catalog import CatalogItem, find_category
from scaenographia.scene.models import Dims, RoomAnchor, SceneObject, WallAnchor
from scaenographia.scene.resolved import DerivedRoom, ResolvedScene

SEED = 7
GAP = 0.02  # between furniture and walls or other furniture
AREA_EPS = 1e-3
WALL_STEP = 0.1
FREE_STEP = 0.15
MAX_FREE = 500  # free positions per item; the grid coarsens past this
ITERATIONS = 200
SAMPLES = 24
GIVE_UP = 0.25  # a relation costing more than this is reported as given up
PATH_WEIGHT = 3.0  # per piece no walkable path reaches, and per pinched walkway
DOORS = ("door", "sliding", "pocket", "archway")


class SolveError(ValueError):
    """Nothing valid fits; the message says what and why."""


@dataclass(frozen=True)
class Cand:
    x: float
    y: float
    yaw: float
    wall: bool
    foot: Polygon
    clear: BaseGeometry | None  # the clearances around it that stay free
    item: str


@dataclass
class Want:
    key: str  # item id, plus #n for repeated items
    item: Item
    category: str
    asset_id: str | None
    w: float
    d: float
    h: float
    clearance: tuple[
        float, float, float
    ]  # in front, at a side (or both, away from walls), behind
    cands: list[Cand] = field(default_factory=list)


@dataclass
class Solution:
    ops: list[Op]
    placed: list[str]
    gave_up: list[str]


def _front(yaw: float) -> tuple[float, float]:
    t = math.radians(yaw)
    return -math.sin(t), math.cos(t)


def _rect(cx: float, cy: float, yaw: float, w: float, d: float) -> Polygon:
    t = math.radians(yaw)
    c, s = math.cos(t), math.sin(t)
    pts = [(-w / 2, -d / 2), (w / 2, -d / 2), (w / 2, d / 2), (-w / 2, d / 2)]
    return Polygon([(cx + u * c - v * s, cy + u * s + v * c) for u, v in pts])


def _cand(
    x: float, y: float, yaw: float, wall: bool, want: Want, s: "Site"
) -> Cand | None:
    fx, fy = _front(yaw)
    sx, sy = fy, -fx  # across the piece
    front, side, back = want.clearance
    zones = []
    if front > 0:
        off = want.d / 2 + front / 2
        zones.append(_rect(x + fx * off, y + fy * off, yaw, want.w, front))
    if back > 0:
        off = want.d / 2 + back / 2
        zones.append(_rect(x - fx * off, y - fy * off, yaw, want.w, back))
    if side > 0:
        off = want.w / 2 + side / 2
        sides = [
            _rect(x + k * sx * off, y + k * sy * off, yaw, side, want.d)
            for k in (1, -1)
        ]
        room = s.interior.buffer(1e-6)
        sides = [
            z for z in sides if room.contains(z)
        ]  # one side may stand against a wall
        if not sides:
            return None
        zones += sides
    clear = unary_union(zones) if zones else None
    foot = _rect(x, y, yaw, want.w, want.d)
    return Cand(
        round(x, 4), round(y, 4), round(yaw % 360, 4), wall, foot, clear, want.item.id
    )


@dataclass
class Site:
    room: DerivedRoom
    interior: BaseGeometry  # the room's floor, walls taken out
    domain: BaseGeometry  # the part of it the region allows
    obstacles: BaseGeometry  # existing furniture, built-ins, door swings and landings
    solid: BaseGeometry  # existing furniture and built-ins: what a clearance may not overlap
    furniture: list[Polygon]  # existing pieces, for the walkable path
    windows: list[tuple[Polygon, float]]  # zone in front of each window, its sill
    walls: BaseGeometry
    doors: list[Point]  # just inside each door
    axis: float  # the room's main direction, degrees
    existing: dict[str, list[Cand]]  # category -> pieces already in the room


def site(
    r: ResolvedScene, room: DerivedRoom, region: BaseGeometry, program: Program
) -> Site:
    assert room.polygon is not None
    poly = from_shape(room.polygon)
    walls = unary_union([from_shape(w.footprint) for w in r.walls])
    interior = poly.difference(walls)
    domain = interior.intersection(region) if region.area > 1e-6 else interior
    door_clear, walkway = program.clearances["door"], program.clearances["walkway"]
    by_wall = {w.id: w for w in r.scene.walls}
    blocked: list[BaseGeometry] = []
    doors: list[Point] = []
    windows = []
    for o in r.scene.openings:
        wall = by_wall[o.wall_id]
        if o.type == "window":
            windows.append(
                (opening_rect(wall, o, margin=0.3).intersection(interior), o.sill)
            )  # type: ignore[arg-type]
            continue
        landing = opening_rect(wall, o, margin=door_clear).intersection(interior)
        if landing.area < 1e-6:
            continue
        blocked.append(landing)
        mid = LineString([wall.a, wall.b]).interpolate(o.offset + o.width / 2)
        (ax, ay), (bx, by) = wall.a, wall.b
        n = (-(by - ay) / wall.length, (bx - ax) / wall.length)
        for sign in (1, -1):
            p = Point(mid.x + sign * n[0] * (wall.thickness / 2 + walkway / 2 + 0.05),
                      mid.y + sign * n[1] * (wall.thickness / 2 + walkway / 2 + 0.05))  # fmt: skip
            if interior.contains(p):
                doors.append(p)
    for og in r.openings:
        if og.swing is not None:
            blocked.append(swing_polygon(og.swing).intersection(poly))
    furniture: list[Polygon] = []
    existing: dict[str, list[Cand]] = {}
    near = poly.buffer(0.5)
    for obj in r.scene.objects:
        pose = r.poses.get(obj.id)
        if pose is None:
            continue
        f = footprint(pose, obj.dims)
        if f.intersects(near):
            furniture.append(f)
            if obj.anchor.room_id == room.id:
                existing.setdefault(obj.category, []).append(
                    Cand(pose.x, pose.y, pose.yaw, False, f, None, obj.id)
                )
    aisle = program.clearances.get("work_aisle", 0.0)
    for b in r.builtins.values():
        f = floor_footprint(b)
        if not f.intersects(near):
            continue
        furniture.append(f)
        if aisle:  # a kitchen run keeps its work aisle free
            for m in b.modules:
                if m.z == 0:
                    fx, fy = _front(m.yaw)
                    off = m.d / 2 + aisle / 2
                    blocked.append(
                        _rect(m.x + fx * off, m.y + fy * off, m.yaw, m.w, aisle)
                    )
    rect = poly.minimum_rotated_rectangle
    (x0, y0), (x1, y1) = list(rect.exterior.coords)[:2]  # type: ignore[union-attr]
    axis = math.degrees(math.atan2(y1 - y0, x1 - x0)) % 90
    return Site(room, interior, domain, unary_union([*blocked, *furniture]),
        unary_union(furniture), furniture, windows, walls,
                doors, axis, existing)  # fmt: skip


def _static_ok(c: Cand, want: Want, s: Site) -> bool:
    inside = s.domain.buffer(1e-6)
    if not inside.contains(c.foot) or c.foot.intersection(s.obstacles).area > AREA_EPS:
        return False
    if c.clear is not None and (not s.interior.buffer(1e-6).contains(c.clear)
                                or c.clear.intersection(s.solid).area > AREA_EPS):  # fmt: skip
        return False
    return not any(
        want.h > sill and c.foot.intersection(z).area > AREA_EPS
        for z, sill in s.windows
    )


def candidates(want: Want, s: Site) -> list[Cand]:
    """Backs against each wall face the domain reaches, then a grid on the room's axes."""
    out: list[Cand | None] = []
    for poly in polygons(s.domain):
        for ring in [poly.exterior, *poly.interiors]:
            pts = list(ring.coords)
            for p, q in itertools.pairwise(pts):
                length = math.dist(p, q)
                mid = ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2)
                if length + 1e-9 < want.w or s.walls.distance(Point(mid)) > 0.02:
                    continue
                u = ((q[0] - p[0]) / length, (q[1] - p[1]) / length)
                n = (-u[1], u[0])
                if not poly.contains(Point(mid[0] + n[0] * 0.05, mid[1] + n[1] * 0.05)):
                    n = (-n[0], -n[1])
                yaw = math.degrees(math.atan2(-n[0], n[1]))
                out_d = want.d / 2 + GAP
                ts = {round(length / 2, 3)}
                t = want.w / 2 + GAP
                while t <= length - want.w / 2 - GAP + 1e-9:
                    ts.add(round(t, 3))
                    t += WALL_STEP
                for t in sorted(ts):
                    x, y = (
                        p[0] + u[0] * t + n[0] * out_d,
                        p[1] + u[1] * t + n[1] * out_d,
                    )
                    out.append(_cand(x, y, yaw, True, want, s))
    step = FREE_STEP
    bx0, by0, bx1, by1 = s.domain.bounds
    while ((bx1 - bx0) / step) * ((by1 - by0) / step) > MAX_FREE:
        step *= 1.25
    a = math.radians(s.axis)
    c, sn = math.cos(a), math.sin(a)
    cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
    half = math.hypot(bx1 - bx0, by1 - by0) / 2
    k = int(half / step) + 1
    for i in range(-k, k + 1):
        for j in range(-k, k + 1):
            u, v = i * step, j * step
            x, y = cx + u * c - v * sn, cy + u * sn + v * c
            if not s.domain.contains(Point(x, y)):
                continue
            for turn in (0, 90, 180, 270):
                out.append(_cand(x, y, s.axis + turn, False, want, s))
    return [cand for cand in out if cand is not None and _static_ok(cand, want, s)]


def _clash(c: Cand, others: list[Cand], related: set[tuple[str, str]]) -> bool:
    """Overlaps, or one standing in the other's clearance; a piece related to another (a chair
    to its table, a nightstand to its bed) may stand in that one's clearance."""
    for o in others:
        if c.foot.intersection(o.foot).area > AREA_EPS:
            return True
        if (c.clear is not None and (o.item, c.item) not in related
                and c.clear.intersection(o.foot).area > AREA_EPS):  # fmt: skip
            return True
        if (o.clear is not None and (c.item, o.item) not in related
                and o.clear.intersection(c.foot).area > AREA_EPS):  # fmt: skip
            return True
    return False


def _span(foot: Polygon, ax: float, ay: float) -> tuple[float, float]:
    ds = [x * ax + y * ay for x, y in foot.exterior.coords]
    return min(ds), max(ds)


def _relation_cost(rel: Relation, c: Cand, t: Cand) -> float:
    if rel.type == "against_wall":
        return 0.0 if c.wall else 1.0
    gap = c.foot.distance(t.foot)
    lo = float(rel.min_m)
    out = max(0.0, lo - gap) + (
        max(0.0, gap - rel.max_m) if rel.max_m is not None else 0.0
    )
    tx, ty = _front(t.yaw)
    if rel.type == "facing":  # towards the nearest point of the target, not its centre
        _, q = nearest_points(Point(c.x, c.y), t.foot)
        dx, dy = q.x - c.x, q.y - c.y
        dist = math.hypot(dx, dy)
        if dist < 1e-9:
            return 2.0
        fx, fy = _front(c.yaw)
        angle = math.degrees(math.acos(max(-1.0, min(1.0, (fx * dx + fy * dy) / dist))))
        return angle / 90 + 2 * out
    if rel.type == "centred_on":
        dx, dy = c.x - t.x, c.y - t.y
        return abs(dx * ty - dy * tx) / 0.5  # off the target's front axis
    if rel.type == "beside":  # backs in line (a nightstand by the bed's head), close by
        return 2 * out + abs(_span(c.foot, tx, ty)[0] - _span(t.foot, tx, ty)[0]) / 0.5
    return out  # near


class _Layout:
    def __init__(self, wants: list[Want], s: Site, program: Program):
        self.wants = {w.key: w for w in wants}
        self.s = s
        self.program = program
        self.at: dict[str, Cand] = {}
        self.related = {
            (w.item.id, r.target) for w in wants for r in w.item.relations if r.target
        }

    def target(self, key: str, rel: Relation) -> Cand | None:
        """The nearest placed piece of the target item, else one already in the room."""
        if rel.target is None:
            return None
        mine = self.at[key]
        placed = [
            c for k, c in self.at.items() if k.split("#")[0] == rel.target and k != key
        ]
        if not placed:
            item = next((i for i in self.program.items if i.id == rel.target), None)
            placed = self.s.existing.get(item.category, []) if item else []
        return min(
            placed, key=lambda c: (c.foot.distance(mine.foot), c.x, c.y), default=None
        )

    def costs(self, key: str) -> list[tuple[Relation, float]]:
        out = []
        for rel in self.wants[key].item.relations:
            if rel.type == "against_wall":
                out.append((rel, _relation_cost(rel, self.at[key], self.at[key])))
            elif (t := self.target(key, rel)) is not None:
                out.append((rel, _relation_cost(rel, self.at[key], t)))
        return out

    def relations(self) -> float:
        return sum(rel.weight * c for k in self.at for rel, c in self.costs(k))

    def unreachable(self) -> list[str]:
        if not self.s.doors:
            return []
        r = self.program.clearances["walkway"] / 2
        solid = unary_union([*self.s.furniture, *(c.foot for c in self.at.values())])
        free = self.s.interior.buffer(-r).difference(solid.buffer(r))
        parts = polygons(free)
        reach = unary_union(
            [p for p in parts if any(p.distance(d) < 0.05 for d in self.s.doors)]
        )
        if reach.is_empty:
            return sorted(self.at)
        ok = {k for k, c in self.at.items() if c.foot.distance(reach) <= r + 0.1}
        grew = True
        while grew:  # a chair tucked at its table is reached by pulling it out
            grew = False
            for k, c in self.at.items():
                if k in ok:
                    continue
                for rel in self.wants[k].item.relations:
                    t = next((j for j in ok if j.split("#")[0] == rel.target
                              and self.at[j].foot.distance(c.foot) < 0.3), None)  # fmt: skip
                    if t is not None:
                        ok.add(k)
                        grew = True
                        break
        return sorted(set(self.at) - ok)

    def pinches(self) -> list[list[str]]:
        """Gaps narrower than the walkway that split the free floor (as design/validate.py
        reports them): the placed pieces beside each one."""
        width = self.program.clearances["walkway"]
        mine = {k: c.foot for k, c in self.at.items()}
        free = self.s.interior.difference(
            unary_union([*self.s.furniture, *mine.values()])
        )
        opened = free.buffer(-width / 2).buffer(width / 2)
        parts = polygons(opened)
        if len(parts) <= len(polygons(free)):
            return []
        out = []
        for gap in polygons(free.difference(opened.buffer(1e-6))):
            if sum(gap.buffer(1e-3).intersects(p) for p in parts) >= 2:
                out.append(sorted(k for k, f in mine.items() if f.distance(gap) < 1e-3))
        return [ks for ks in out if ks]

    def total(self) -> float:
        return (self.relations() + PATH_WEIGHT * len(self.unreachable())
                + PATH_WEIGHT * len(self.pinches()))  # fmt: skip

    def fits(self, key: str, c: Cand) -> bool:
        return not _clash(c, [o for k, o in self.at.items() if k != key], self.related)


def _order(items: list[Item]) -> list[Item]:
    """Required first, then each item after the items it relates to."""
    ids = {i.id for i in items}
    done: list[Item] = []
    left = sorted(items, key=lambda i: not i.required)
    while left:
        for i in left:
            deps = {
                r.target for r in i.relations if r.target in ids and r.target != i.id
            }
            if deps <= {d.id for d in done}:
                done.append(i)
                left.remove(i)
                break
        else:  # a cycle: take the next one as it is
            done.append(left.pop(0))
    return done


def _wants(
    items: list[Item], program: Program, catalog: dict[str, CatalogItem]
) -> list[Want]:
    out = []
    for item in _order(items):
        found = find_category(catalog, item.category)
        if item.size is None and found is None:
            raise SolveError(
                f"{item.id}: no {item.category} in the catalogue; add one or give the program a size"
            )
        w, d, h = item.size or found[1].size  # type: ignore[index]
        asset = found[0] if found and found[0] != item.category else None
        c = program.clearances
        clear = tuple(
            c[n] if n else 0.0
            for n in (item.front_clearance, item.side_clearance, item.back_clearance)
        )
        for n in range(item.count):
            key = item.id if item.count == 1 else f"{item.id}#{n + 1}"
            out.append(Want(key, item, item.category, asset, w, d, h, clear))  # type: ignore[arg-type]
    return out


def solve(
    r: ResolvedScene, room: DerivedRoom, region: BaseGeometry, program: Program, items: list[Item],
    catalog: dict[str, CatalogItem], seed: int = SEED,
) -> Solution:  # fmt: skip
    s = site(r, room, region, program)
    if s.domain.area < 0.2:
        raise SolveError("the region has almost no free floor in the room")
    wants = _wants(items, program, catalog)
    lay = _Layout(wants, s, program)
    gave_up: list[str] = []
    for want in wants:
        want.cands = candidates(want, s)
        best: tuple[float, Cand] | None = None
        centre = s.domain.centroid
        for c in want.cands:
            if not lay.fits(want.key, c):
                continue
            lay.at[want.key] = c
            cost = sum(
                rel.weight * x for rel, x in lay.costs(want.key)
            ) + 0.001 * Point(c.x, c.y).distance(centre)
            del lay.at[want.key]
            if best is None or cost < best[0] - 1e-9:
                best = (cost, c)
        if best is None:
            fr, sd, bk = want.clearance
            extra = ", ".join(
                f"{v:g} m {where}"
                for v, where in ((fr, "in front"), (sd, "at the sides"), (bk, "behind"))
                if v
            )
            size = f"{want.w:.2f} x {want.d:.2f} m" + (
                f" plus {extra}" if extra else ""
            )
            b = s.domain.bounds
            msg = (f"no room for the {want.category.replace('_', ' ')} ({size}) in the {b[2] - b[0]:.1f} x "
                   f"{b[3] - b[1]:.1f} m of free floor here, clear of doors and other furniture")  # fmt: skip
            if want.item.required:
                raise SolveError(msg)
            gave_up.append(msg)
            continue
        lay.at[want.key] = best[1]

    rng = random.Random(seed)
    current = lay.total()
    keys = sorted(lay.at)
    for _ in range(ITERATIONS if keys else 0):
        key = rng.choice(keys)
        old = lay.at[key]
        pool = lay.wants[key].cands
        trial = rng.sample(pool, min(SAMPLES, len(pool)))
        best_rel, best_c = lay.relations(), None
        for c in trial:
            if c == old or not lay.fits(key, c):
                continue
            lay.at[key] = c
            rel = lay.relations()
            if rel < best_rel - 1e-9:
                best_rel, best_c = rel, c
        lay.at[key] = old
        if best_c is None and not lay.unreachable() and not lay.pinches():
            continue
        if best_c is None:  # try to open a path: the best sample that reaches more
            best_c = next((c for c in trial if c != old and lay.fits(key, c)), None)
            if best_c is None:
                continue
        lay.at[key] = best_c
        total = lay.total()
        if total < current - 1e-9:
            current = total
        else:
            lay.at[key] = old

    for key in sorted(lay.at):
        for rel, cost in lay.costs(key):
            if cost > GIVE_UP:
                what = rel.type.replace("_", " ") + (
                    f" {rel.target}" if rel.target else ""
                )
                gave_up.append(f"{key}: {what}")
    gave_up += [f"{key}: walkable path from the door" for key in lay.unreachable()]
    width = program.clearances["walkway"]
    gave_up += [f"{' / '.join(ks)}: walkway of {width:g} m" for ks in lay.pinches()]
    ops = [
        PlaceObject(object=_object(r, room, lay.wants[k], c, region))
        for k, c in sorted(lay.at.items())
    ]
    return Solution(ops=ops, placed=sorted(lay.at), gave_up=gave_up)  # type: ignore[arg-type]


def _object(
    r: ResolvedScene, room: DerivedRoom, want: Want, c: Cand, region: BaseGeometry
) -> SceneObject:
    digest = hashlib.sha1(f"{room.id}|{region.wkt}|{want.key}".encode()).hexdigest()[:6]
    oid = f"{want.key.replace('#', '-')}-{digest}"
    return SceneObject(id=oid, category=want.category, asset_id=want.asset_id, anchor=_anchor(r, room, want, c),
                       dims=Dims(w=want.w, d=want.d, h=want.h), source="solver")  # fmt: skip


def _anchor(
    r: ResolvedScene, room: DerivedRoom, want: Want, c: Cand
) -> WallAnchor | RoomAnchor:
    """Against a wall: anchored to it, so it follows wall edits; else to the room."""
    if c.wall:
        fx, fy = _front(c.yaw)
        back = Point(c.x - fx * (want.d / 2 + GAP), c.y - fy * (want.d / 2 + GAP))
        wall = min(
            r.scene.walls, key=lambda w: (LineString([w.a, w.b]).distance(back), w.id)
        )
        (ax, ay), (bx, by) = wall.a, wall.b
        ux, uy = (bx - ax) / wall.length, (by - ay) / wall.length
        left = (-uy, ux)
        side = "left" if fx * left[0] + fy * left[1] > 0 else "right"
        n = left if side == "left" else (uy, -ux)
        offset = (c.x - ax) * ux + (c.y - ay) * uy
        across = (c.x - ax) * n[0] + (c.y - ay) * n[1]
        base = math.degrees(math.atan2(n[1], n[0])) - 90
        yaw_rel = (c.yaw - base + 180) % 360 - 180
        return WallAnchor(room_id=room.id, wall_id=wall.id, side=side, offset_m=round(offset, 5),  # type: ignore[arg-type]
                          distance_from_wall_m=round(across - wall.thickness / 2 - want.d / 2, 5),
                          yaw_rel=round(yaw_rel, 4))  # fmt: skip
    return room_anchor(room, c.x, c.y, c.yaw)
