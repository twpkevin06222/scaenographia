"""Region prompts that furnish: furnish_zone runs the zone solver over a room program, and
generate_builtin lays a fitted run along the wall the region follows."""

import uuid

from shapely import LineString, Point, Polygon
from shapely.geometry.base import BaseGeometry

from scaenographia.design.ops import AddBuiltIn
from scaenographia.fixtures.builtins import LayoutError, layout
from scaenographia.fixtures.constants import FAMILIES
from scaenographia.fixtures.programs import find_zone, load_programs
from scaenographia.fixtures.solver import SolveError, solve
from scaenographia.geometry.walls import from_shape
from scaenographia.objects.catalog import CatalogItem
from scaenographia.prompting.region import Region
from scaenographia.prompting.resolvers import Candidate, ResolveError
from scaenographia.prompting.tools import FurnishZone, GenerateBuiltIn
from scaenographia.scene.models import BuiltInRun
from scaenographia.scene.resolved import DerivedRoom, ResolvedScene
from scaenographia.styling.light_prompting import _nearest_wall, _rooms, _wall_side

DOORS = ("door", "sliding", "pocket", "archway")
END_GAP = 0.01  # a run stops this short of a corner or a door frame


def _room(r: ResolvedScene, g: BaseGeometry) -> DerivedRoom:
    """The labelled room holding most of the region (or the point/line)."""
    best = max(((poly.intersection(g.buffer(0.05)).area, room.id, room) for room, poly in _rooms(r)),
               default=None, key=lambda t: (t[0], t[1]))  # fmt: skip
    if best is None or best[0] <= 0:
        raise ResolveError("the region is not in a labelled room: label the room first")
    return best[2]


def furnish_zone(
    args: FurnishZone, r: ResolvedScene, region: Region, catalog: dict[str, CatalogItem]
) -> list[Candidate]:
    g = region.geometry()
    room = _room(r, g)
    programs = load_programs()
    program_type, zone = args.program, args.zone
    if program_type is None and zone is None:
        found = find_zone(programs, args.purpose, room.type)
        program_type, zone = found if found else (room.type, None)
    program_type = program_type or room.type
    if program_type not in programs:
        raise ResolveError(f"no room program for a {program_type} (programs/ has "
                           f"{', '.join(sorted(programs))}); say which to use")  # fmt: skip
    program = programs[program_type]
    if (
        zone is None
        and args.zone is None
        and (found := find_zone({program_type: program}, args.purpose, None))
    ):
        zone = found[1]
    if zone is not None and zone not in program.zones:
        raise ResolveError(
            f"the {program_type} program has no {zone} zone; it has {', '.join(program.zones)}"
        )
    area = g if g.area > 1e-6 else Polygon()
    try:
        sol = solve(r, room, area, program, program.zone_items(zone), catalog)
    except SolveError as e:
        raise ResolveError(str(e)) from None
    what = f"{zone} zone" if zone else f"{program_type} furniture"
    label = f"{what} in {room.label}: {', '.join(sol.placed)}"
    if sol.gave_up:
        label += f" (gave up: {'; '.join(sol.gave_up)})"
    return [Candidate(label=label, ops=sol.ops)]  # type: ignore[arg-type]


def _free_spans(
    lo: float, hi: float, blocked: list[tuple[float, float]]
) -> list[tuple[float, float]]:
    spans = [(lo, hi)]
    for a, b in blocked:
        spans = [piece for s0, s1 in spans
                 for piece in ((s0, min(s1, a)), (max(s0, b), s1)) if piece[1] - piece[0] > 1e-6]  # fmt: skip
    return spans


def generate_builtin(
    args: GenerateBuiltIn, r: ResolvedScene, region: Region
) -> list[Candidate]:
    g = region.geometry()
    wall = _nearest_wall(r, g)
    room = _room(r, g)
    c = g.centroid
    side = _wall_side(wall, c)
    # the stretch of the wall's face inside the room
    (ax, ay), (bx, by) = wall.a, wall.b
    ux, uy = (bx - ax) / wall.length, (by - ay) / wall.length
    k = (wall.thickness / 2 + 0.02) * (1 if side == "left" else -1)
    face = LineString([(ax - uy * k, ay + ux * k), (bx - uy * k, by + ux * k)])
    assert room.polygon is not None
    walls = [from_shape(w.footprint) for w in r.walls if w.wall_id != wall.id]
    inside = from_shape(room.polygon)
    for f in walls:
        inside = inside.difference(f)
    line = LineString([wall.a, wall.b])
    on_face = face.intersection(inside)
    parts = (
        [on_face]
        if isinstance(on_face, LineString)
        else list(getattr(on_face, "geoms", []))
    )
    ts = sorted(
        (line.project(Point(p)) for part in parts for p in part.coords), key=float
    )
    if not ts:
        raise ResolveError(f"wall {wall.id} has no face inside {room.label}")
    lo, hi = ts[0] + END_GAP, ts[-1] - END_GAP
    if g.area > 1e-6 or g.length > 0.2:  # the drawn extent, else the whole face
        coords = list(g.exterior.coords) if isinstance(g, Polygon) else list(g.coords)  # type: ignore[attr-defined]
        proj = [line.project(Point(p)) for p in coords]
        lo, hi = max(lo, min(proj)), min(hi, max(proj))
    fam = FAMILIES[args.family]
    blocked = [(o.offset - END_GAP, o.offset + o.width + END_GAP) for o in r.scene.openings
               if o.wall_id == wall.id and (o.type in DOORS or (o.type == "window" and o.sill < fam.height - 1e-6))]  # fmt: skip
    spans = _free_spans(lo, hi, blocked)
    if not spans:
        raise ResolveError(
            f"no free stretch of wall {wall.id} there: doors or low windows fill it"
        )
    t0, t1 = max(spans, key=lambda s: (s[1] - s[0], -s[0]))
    length = round(t1 - t0, 3)
    try:
        modules = layout(args.family, length)
    except LayoutError as e:
        raise ResolveError(str(e)) from None
    run = BuiltInRun(id=f"{args.family}-{uuid.uuid4().hex[:6]}", family=args.family, room_id=room.id,
                     wall_id=wall.id, side=side, start_m=round(t0, 3), length_m=length,  # type: ignore[arg-type]
                     modules=modules, upper=args.upper and fam.upper is not None)  # fmt: skip
    names = ", ".join(f"{m.kind} {m.width:g}" for m in modules if m.kind != "filler")
    label = f"{args.family.replace('_', ' ')} {length:.2f} m on wall {wall.id} in {room.label}: {names}"
    return [Candidate(label=label, ops=[AddBuiltIn(run=run)])]
