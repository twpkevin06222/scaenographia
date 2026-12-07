"""Built-in runs placed on their wall: one box per module (the 3D view draws them, validation
treats the base run as an obstacle) and plan symbols as polylines, so no client re-derives
them. Kitchen wall units are added over base modules, except over tall units and windows."""

import math

from shapely import Polygon

from scaenographia.design.anchors import wall_pose
from scaenographia.fixtures.builtins import FILLER
from scaenographia.fixtures.constants import FAMILIES, ModuleKind
from scaenographia.scene.models import BuiltInRun, Point2, Scene, WallAnchor
from scaenographia.scene.resolved import Issue, Pose, ResolvedBuiltIn, ResolvedModule

Local = list[tuple[float, float]]
FILLER_KIND = ModuleKind((), symbol="plain")


def _rect(w: float, d: float, inset: float = 0.0) -> Local:
    x, y = w / 2 - inset, d / 2 - inset
    return [(-x, -y), (x, -y), (x, y), (-x, y), (-x, -y)]


def _circle(cx: float, cy: float, r: float, n: int = 16) -> Local:
    return [
        (cx + r * math.cos(2 * math.pi * i / n), cy + r * math.sin(2 * math.pi * i / n))
        for i in range(n + 1)
    ]


def _ellipse(rx: float, ry: float, n: int = 20) -> Local:
    return [
        (rx * math.cos(2 * math.pi * i / n), ry * math.sin(2 * math.pi * i / n))
        for i in range(n + 1)
    ]


def symbol_lines(symbol: str, w: float, d: float) -> list[Local]:
    """A module's plan symbol in its own frame (x across, y towards its front), outline first."""
    out = [_rect(w, d)]
    hw, hd = w / 2, d / 2
    if symbol == "sink":
        out.append(_rect(min(w - 0.16, 0.5), d - 0.2))
    elif symbol == "basin":
        out.append(_ellipse(min(w / 2 - 0.08, 0.25), hd - 0.1))
    elif symbol == "hob":
        r = min(w, d) / 7
        out += [
            _circle(sx * w / 4.5, sy * d / 4.5, r) for sx in (-1, 1) for sy in (-1, 1)
        ]
    elif symbol in ("tall", "appliance"):
        out += [[(-hw, -hd), (hw, hd)], [(-hw, hd), (hw, -hd)]]
    elif symbol == "drawers":
        out += [[(-hw, hd - 0.05), (hw, hd - 0.05)]]
    elif symbol == "hanging":
        out += [[(-hw + 0.03, 0.0), (hw - 0.03, 0.0)]]
        out += [
            [(x, -0.12), (x + 0.04, 0.12)]
            for x in [(-hw + 0.1) + 0.12 * i for i in range(int((w - 0.15) / 0.12))]
        ]
    elif symbol == "shelves":
        out += [[(-hw, -hd / 3), (hw, -hd / 3)], [(-hw, hd / 3), (hw, hd / 3)]]
    elif symbol == "doors":
        out += [[(-hw, hd), (0.0, -hd)], [(0.0, -hd), (hw, hd)]]
    elif symbol in ("media", "seat"):
        out.append(_rect(w, d, 0.04))
    return out


def _place(pose: Pose, lines: list[Local]) -> list[list[Point2]]:
    c, s = math.cos(math.radians(pose.yaw)), math.sin(math.radians(pose.yaw))
    return [
        [
            (round(pose.x + u * c - v * s, 5), round(pose.y + u * s + v * c, 5))
            for u, v in line
        ]
        for line in lines
    ]


def _windows(scene: Scene, wall_id: str) -> list[tuple[float, float, float, float]]:
    """(from, to along the wall, sill, top) of the wall's windows."""
    return [(o.offset, o.offset + o.width, o.sill, o.sill + o.height)
            for o in scene.openings if o.wall_id == wall_id and o.type == "window"]  # fmt: skip


def resolve_builtin(run: BuiltInRun, scene: Scene) -> ResolvedBuiltIn | Issue:
    f = FAMILIES[run.family]
    windows = _windows(scene, run.wall_id)
    base: list[ResolvedModule] = []
    upper: list[ResolvedModule] = []
    t = run.start_m
    for m in run.modules:
        kind = f.modules.get(m.kind, FILLER_KIND) if m.kind != FILLER else FILLER_KIND
        d, h = kind.depth or f.depth, kind.height or f.height
        anchor = WallAnchor(
            room_id=run.room_id,
            wall_id=run.wall_id,
            side=run.side,
            offset_m=t + m.width / 2,
        )
        pose = wall_pose(f"{run.family} {m.kind}", run.id, d, anchor, scene)
        if not isinstance(pose, Pose):
            return pose
        base.append(ResolvedModule(kind=m.kind, x=pose.x, y=pose.y, yaw=pose.yaw, w=m.width, d=d, h=h,
                                   z=kind.elevation, symbol=_place(pose, symbol_lines(kind.symbol, m.width, d))))  # fmt: skip
        up_name = f.upper_over.get(m.kind, f.upper) if run.upper else None
        up = (
            f.modules.get(up_name)
            if up_name and m.kind != FILLER and h <= f.height + 1e-6
            else None
        )
        if up is not None and up_name is not None:
            ud, uh = up.depth or f.depth, up.height or f.height
            span = (t, t + m.width)
            clear = all(b <= span[0] or a >= span[1] or top <= up.elevation or sill >= up.elevation + uh
                        for a, b, sill, top in windows)  # fmt: skip
            upose = wall_pose(f"{run.family} {up_name}", run.id, ud, anchor, scene)
            if clear and isinstance(upose, Pose):
                upper.append(ResolvedModule(kind=up_name, x=upose.x, y=upose.y, yaw=upose.yaw, w=m.width, d=ud,
                                            h=uh, z=up.elevation, symbol=_place(upose, [_rect(m.width, ud)])))  # fmt: skip
        t += m.width
    wall = next((w for w in scene.walls if w.id == run.wall_id), None)
    if wall is not None and run.start_m + run.length_m > wall.length + 1e-6:
        return Issue(code="anchor_off_wall", message=f"{run.family} {run.id} runs past the end of wall {wall.id}",
                     ids=[run.id, wall.id], at=(base[-1].x, base[-1].y) if base else None)  # fmt: skip
    return ResolvedBuiltIn(family=run.family, room_id=run.room_id, modules=base + upper)


def module_footprint(m: ResolvedModule) -> Polygon:
    c, s = math.cos(math.radians(m.yaw)), math.sin(math.radians(m.yaw))
    return Polygon(
        [(m.x + u * c - v * s, m.y + u * s + v * c) for u, v in _rect(m.w, m.d)[:4]]
    )


def floor_footprint(b: ResolvedBuiltIn) -> Polygon:
    """What stands on the floor: the base modules (wall units hang above)."""
    from shapely.ops import unary_union

    return unary_union([module_footprint(m) for m in b.modules if m.z == 0])  # type: ignore[return-value]


def resolve_builtins(scene: Scene) -> tuple[dict[str, ResolvedBuiltIn], list[Issue]]:
    out: dict[str, ResolvedBuiltIn] = {}
    issues: list[Issue] = []
    for run in scene.builtins:
        got = resolve_builtin(run, scene)
        if isinstance(got, Issue):
            issues.append(got)
        else:
            out[run.id] = got
    return out, issues
