"""Resolved scene -> space-plan sheets as SVG (paper millimetres), then one PDF.

Sheets: furniture plan (symbols, wall dimensions, room names and areas), finishes plan
(materials legend per room and role), lighting plan (symbols and legend), room schedule, and
a warnings appendix when there are warnings. Plans are drawn in plan metres inside a group
scaled to paper millimetres, with plan y down the page as in the 2D editor.
"""

import io
import math
import textwrap
from collections import defaultdict
from collections.abc import Callable
from datetime import date
from typing import Literal
from xml.sax.saxutils import escape

import cairocffi
import cairosvg.parser
import cairosvg.surface

from scaenographia.design.anchors import annotation_at
from scaenographia.scene.models import LIGHT_KINDS, ROLES, LightKind, Role
from scaenographia.scene.resolved import ResolvedScene, Shape

Paper = Literal["A3", "A4"]
PAPERS: dict[Paper, tuple[float, float]] = {
    "A3": (420, 297),
    "A4": (297, 210),
}  # landscape
SCALES = (50, 100)
MARGIN = 10.0  # mm, paper edge to frame
SIDE = 90.0  # mm, the right-hand column: legend above, title block below
TITLE_H = 62.0  # mm, title block height
DIM_GAP = 6.0  # mm, exterior wall face to its dimension line; inner walls hug theirs
DIM_GAP_INNER = 2.5
PLAN_PAD = 14.0  # mm kept clear around the plan for dimensions
INK = "#222"
FONT = 'font-family="DejaVu Sans, Arial, sans-serif"'
LIGHT_LABEL: dict[LightKind, str] = {
    "downlight": "Downlight",
    "pendant": "Pendant",
    "wall": "Wall light",
    "floor_lamp": "Floor lamp",
    "table_lamp": "Table lamp",
    "strip": "LED strip",
}


def _f(v: float) -> str:
    return f"{v:.4f}".rstrip("0").rstrip(".")


def _text(
    x: float,
    y: float,
    s: str,
    size: float,
    anchor: str = "start",
    extra: str = "",
) -> str:
    return (
        f'<text x="{_f(x)}" y="{_f(y)}" font-size="{_f(size)}" text-anchor="{anchor}" '
        f'{FONT} fill="{INK}" {extra}>{escape(s)}</text>'
    )


def _ring(points: list[tuple[float, float]], close: bool = True) -> str:
    d = " L ".join(f"{_f(x)} {_f(y)}" for x, y in points)
    return f"M {d}{' Z' if close else ''}"


def _shape_d(s: Shape) -> str:
    return " ".join(_ring(r) for r in (s.exterior, *s.holes))


class _Plan:
    """Where the plan sits on the sheet: metres -> paper mm, and u = metres per paper mm."""

    def __init__(self, r: ResolvedScene, paper: Paper, scale: int | None) -> None:
        pts = [p for s in r.plan_outline for p in s.exterior] or [(0.0, 0.0)]
        self.x0, self.x1 = min(p[0] for p in pts), max(p[0] for p in pts)
        self.y0, self.y1 = min(p[1] for p in pts), max(p[1] for p in pts)
        pw, ph = PAPERS[paper]
        self.area = (MARGIN, MARGIN, pw - 2 * MARGIN - SIDE, ph - 2 * MARGIN)
        need_w = (self.x1 - self.x0) * 1000
        need_h = (self.y1 - self.y0) * 1000
        if scale is not None and scale not in SCALES:
            raise ValueError(f"scale must be one of {SCALES} (1:n), not {scale}")
        for s in (scale,) if scale else SCALES:
            if (
                need_w / s + 2 * PLAN_PAD <= self.area[2]
                and need_h / s + 2 * PLAN_PAD <= self.area[3]
            ):
                self.scale = s
                break
        else:
            raise ValueError(
                f"the plan ({need_w / 1000:.1f} x {need_h / 1000:.1f} m) does not fit "
                f"{paper} at 1:{scale or SCALES[-1]}"
            )
        self.u = self.scale / 1000

    def group(self, body: str) -> str:
        k = 1000 / self.scale
        ax, ay, aw, ah = self.area
        cx = ax + aw / 2 - (self.x0 + self.x1) / 2 * k
        cy = ay + ah / 2 - (self.y0 + self.y1) / 2 * k
        return (
            f'<g class="plan" transform="translate({_f(cx)} {_f(cy)}) scale({_f(k)})">'
            f"{body}</g>"
        )


def _walls(r: ResolvedScene, u: float, fill: str = INK) -> str:
    d = " ".join(_shape_d(s) for g in r.walls for s in g.outline)
    return (
        f'<path class="walls" d="{d}" fill="{fill}" fill-rule="evenodd" stroke="none"/>'
    )


def _openings(r: ResolvedScene, u: float) -> str:
    out: list[str] = []
    walls = {w.id: w for w in r.scene.walls}
    line = f'stroke="{INK}" stroke-width="{_f(0.18 * u)}"'
    sw_ = f'{line} fill="none"'
    for og, o in zip(r.openings, r.scene.openings, strict=True):
        if o.type == "window":
            w = walls[o.wall_id]
            ux, uy = (w.b[0] - w.a[0]) / w.length, (w.b[1] - w.a[1]) / w.length
            nx, ny = -uy * w.thickness / 2, ux * w.thickness / 2
            (ax, ay), (bx, by) = og.a, og.b
            frame = [
                (ax + nx, ay + ny),
                (bx + nx, by + ny),
                (bx - nx, by - ny),
                (ax - nx, ay - ny),
            ]
            out.append(f'<path d="{_ring(frame)}" fill="#fff" {line}/>')
            out.append(f'<path d="{_ring([og.a, og.b], False)}" {sw_}/>')
        elif og.swing is not None:
            s = og.swing
            pa = (
                s.hinge[0] + s.radius * math.cos(math.radians(s.start_deg)),
                s.hinge[1] + s.radius * math.sin(math.radians(s.start_deg)),
            )
            pb = (
                s.hinge[0] + s.radius * math.cos(math.radians(s.end_deg)),
                s.hinge[1] + s.radius * math.sin(math.radians(s.end_deg)),
            )
            large = 1 if (s.end_deg - s.start_deg) % 360 > 180 else 0
            # The leaf is drawn open, at the arc end that is not the closed position (as dxf.py).
            other = og.b if math.dist(s.hinge, og.a) < 1e-9 else og.a
            closed = math.degrees(
                math.atan2(other[1] - s.hinge[1], other[0] - s.hinge[0])
            )
            leaf = pb if abs((closed - s.start_deg + 180) % 360 - 180) < 1e-6 else pa
            out.append(
                f'<path class="door" d="M {_f(pa[0])} {_f(pa[1])} A {_f(s.radius)} {_f(s.radius)} '
                f'0 {large} 1 {_f(pb[0])} {_f(pb[1])}" {sw_} stroke-dasharray="{_f(u)} {_f(u)}"/>'
            )
            out.append(f'<path d="{_ring([s.hinge, leaf], False)}" {sw_}/>')
        else:  # sliding, pocket, archway: the span on the centreline
            out.append(f'<path d="{_ring([og.a, og.b], False)}" {sw_}/>')
    return "".join(out)


def _room_labels(r: ResolvedScene, u: float, sub: Callable[[str], list[str]]) -> str:
    out: list[str] = []
    for room in r.rooms:
        if room.polygon is None:
            continue
        x, y = room.seed
        out.append(_text(x, y, room.label, 3.2 * u, "middle", 'font-weight="bold"'))
        lines = [f"{room.area:.1f} m²", *sub(room.id)]
        for i, line in enumerate(lines):
            out.append(_text(x, y + (3.8 + 3.0 * i) * u, line, 2.4 * u, "middle"))
    return "".join(out)


def _dimensions(r: ResolvedScene, u: float) -> str:
    """One aligned dimension per wall, on the side away from the plan's centre, in mm."""
    cx = sum(p[0] for w in r.scene.walls for p in (w.a, w.b)) / max(
        1, 2 * len(r.scene.walls)
    )
    cy = sum(p[1] for w in r.scene.walls for p in (w.a, w.b)) / max(
        1, 2 * len(r.scene.walls)
    )
    out: list[str] = []
    st = f'stroke="{INK}" stroke-width="{_f(0.13 * u)}"'
    for w in r.scene.walls:
        if w.kind == "boundary":
            continue
        L = w.length
        tx, ty = (w.b[0] - w.a[0]) / L, (w.b[1] - w.a[1]) / L
        nx, ny = -ty, tx
        mx, my = (w.a[0] + w.b[0]) / 2, (w.a[1] + w.b[1]) / 2
        if (mx - cx) * nx + (my - cy) * ny < 0:
            nx, ny = -nx, -ny
        gap = DIM_GAP if w.kind == "exterior" else DIM_GAP_INNER
        off = w.thickness / 2 + gap * u
        a = (w.a[0] + nx * off, w.a[1] + ny * off)
        b = (w.b[0] + nx * off, w.b[1] + ny * off)
        t = 1.2 * u  # tick half-length
        ticks = "".join(
            f'<path d="{_ring([(p[0] - (tx - nx) * t, p[1] - (ty - ny) * t), (p[0] + (tx - nx) * t, p[1] + (ty - ny) * t)], False)}" {st}/>'
            for p in (a, b)
        )
        angle = math.degrees(math.atan2(ty, tx))
        if angle > 90 or angle <= -90:  # keep the text upright
            angle -= 180
        tx_, ty_ = mx + nx * (off + 1.0 * u), my + ny * (off + 1.0 * u)
        # Dominant baseline is poorly supported, so shift the text off the line by hand.
        out.append(
            f'<g class="dim" data-wall="{escape(w.id)}">'
            f'<path class="dim-line" d="{_ring([a, b], False)}" {st}/>{ticks}'
            + _text(
                tx_,
                ty_,
                f"{L * 1000:.0f}",
                2.2 * u,
                "middle",
                f'transform="rotate({_f(angle)} {_f(tx_)} {_f(ty_)})"',
            )
            + "</g>"
        )
    return "".join(out)


def _furniture(r: ResolvedScene, u: float, ink: str = INK) -> str:
    out: list[str] = []
    st = f'stroke="{ink}" stroke-width="{_f(0.18 * u)}" fill="none"'
    for obj in r.scene.objects:
        p = r.poses.get(obj.id)
        if p is None:
            continue
        w, d = obj.dims.w / 2, obj.dims.d / 2
        front = min(0.05, d / 4)
        out.append(
            f'<g class="object" transform="translate({_f(p.x)} {_f(p.y)}) rotate({_f(p.yaw)})">'
            f'<path d="{_ring([(-w, -d), (w, -d), (w, d), (-w, d)])}" {st} fill-opacity="0"/>'
            f'<path d="{_ring([(-w, d - front), (w, d - front)], False)}" {st}/></g>'
        )
        label = obj.category.replace("_", " ")
        out.append(_text(p.x, p.y + 0.8 * u, label, min(2.0 * u, d), "middle"))
    for b in r.builtins.values():
        for m in b.modules:
            for line in m.symbol:
                out.append(f'<path d="{_ring(line, False)}" {st}/>')
    return "".join(out)


COMMENT_OPEN, COMMENT_RESOLVED = "#e07020", "#9a9a9a"


def _comments(r: ResolvedScene, u: float) -> str:
    """Numbered pins, in scene order (the review bundle lists them by the same numbers)."""
    out: list[str] = []
    for i, a in enumerate(r.scene.annotations, 1):
        x, y = annotation_at(a, r.poses)
        fill = COMMENT_OPEN if a.status == "open" else COMMENT_RESOLVED
        out.append(
            f'<g class="comment {a.status}"><title>{escape(a.text)}</title>'
            f'<circle cx="{_f(x)}" cy="{_f(y)}" r="{_f(2.6 * u)}" fill="{fill}" stroke="#fff" stroke-width="{_f(0.4 * u)}"/>'
            f'<text x="{_f(x)}" y="{_f(y + 1.1 * u)}" font-size="{_f(3.0 * u)}" text-anchor="middle" '
            f'{FONT} fill="#fff">{i}</text></g>'
        )
    return "".join(out)


def _light_symbol(kind: LightKind, u: float, length: float = 0) -> str:
    rr = 1.6 * u  # symbol radius on paper: 1.6 mm
    st = f'stroke="{INK}" stroke-width="{_f(0.18 * u)}" fill="#fff"'
    dot = f'fill="{INK}" stroke="none"'
    match kind:
        case "downlight":
            k = rr * 0.7
            return (
                f'<circle r="{_f(rr)}" {st}/>'
                f'<path d="M {_f(-k)} {_f(-k)} L {_f(k)} {_f(k)} M {_f(-k)} {_f(k)} L {_f(k)} {_f(-k)}" {st}/>'
            )
        case "pendant":
            return (
                f'<circle r="{_f(rr * 1.3)}" {st}/><circle r="{_f(rr * 0.45)}" {dot}/>'
            )
        case "wall":
            return (
                f'<path d="M {_f(-rr)} 0 A {_f(rr)} {_f(rr)} 0 0 0 {_f(rr)} 0 Z" {st}/>'
            )
        case "floor_lamp":
            return (
                f'<circle r="{_f(rr * 1.2)}" {st}/><circle r="{_f(rr * 0.3)}" {dot}/>'
                f'<path d="M 0 {_f(-rr * 1.2)} L 0 {_f(rr * 1.2)}" {st}/>'
            )
        case "table_lamp":
            return f'<circle r="{_f(rr)}" {st}/><circle r="{_f(rr * 0.3)}" {dot}/>'
        case "strip":
            half = max(length / 2, rr)
            return (
                f'<rect x="{_f(-half)}" y="{_f(-rr * 0.3)}" width="{_f(2 * half)}" '
                f'height="{_f(rr * 0.6)}" {dot}/>'
            )


def _lights(r: ResolvedScene, u: float) -> str:
    return "".join(
        f'<g class="light" transform="translate({_f(lt.x)} {_f(lt.y)}) rotate({_f(lt.yaw)})">'
        f"{_light_symbol(lt.kind, u, lt.length_m)}</g>"
        for lt in r.lights.values()
    )


def _finishes(r: ResolvedScene) -> dict[str, dict[Role, list[str]]]:
    """Room id -> role -> material ids, roles in schema order."""
    by_room: dict[str, dict[Role, set[str]]] = defaultdict(lambda: defaultdict(set))
    for s in r.surfaces.values():
        if s.room_id and s.role and s.material_id:
            by_room[s.room_id][s.role].add(s.material_id)
    return {
        room: {role: sorted(roles[role]) for role in ROLES if role in roles}
        for room, roles in by_room.items()
    }


def _material_name(r: ResolvedScene, mid: str) -> str:
    m = r.materials.get(mid)
    return m.name if m else f"{mid} (missing)"


# --- side column, title block, tables ---------------------------------------------------


def _side_x(paper: Paper) -> float:
    return PAPERS[paper][0] - MARGIN - SIDE


def _legend(paper: Paper, title: str, rows: list[tuple[str, str]]) -> str:
    """Legend rows (symbol svg drawn at the origin in mm, label); headers have no symbol."""
    x, y = _side_x(paper) + 4, MARGIN + 8
    bottom = PAPERS[paper][1] - MARGIN - TITLE_H - 4
    out = [_text(x, y, title, 3.5, extra='font-weight="bold"')]
    y += 7
    for i, (symbol, label) in enumerate(rows):
        if y > bottom:
            # shortcut: a legend longer than the column is cut; the room schedule lists it all.
            out.append(
                _text(x, y, f"… {len(rows) - i} more, see the room schedule", 2.5)
            )
            break
        if symbol:
            out.append(
                f'<g transform="translate({_f(x + 3)} {_f(y - 1)})">{symbol}</g>'
            )
            out.append(_text(x + 9, y, label, 2.5))
            y += 4.5
        else:
            y += 1.5
            out.append(_text(x, y, label, 2.8, extra='font-weight="bold"'))
            y += 4.5
    return "".join(out)


def _title_block(
    paper: Paper,
    project: str,
    variant: str,
    sheet: str,
    page: int,
    pages: int,
    scale: int | None,
    day: date,
    revision: str,
    north_deg: float,
) -> str:
    x, y = _side_x(paper), PAPERS[paper][1] - MARGIN - TITLE_H
    st = f'stroke="{INK}" stroke-width="0.25" fill="none"'
    out = [
        f'<rect class="title-block" x="{_f(x)}" y="{_f(y)}" width="{SIDE}" height="{TITLE_H}" {st}/>'
    ]
    rows = [
        ("Project", project),
        ("Variant", variant),
        ("Sheet", f"{page}/{pages}  {sheet}"),
        ("Scale", f"1:{scale} @ {paper}" if scale else f"— @ {paper}"),
        ("Date", day.isoformat()),
        ("Revision", revision),
    ]
    for i, (k, v) in enumerate(rows):
        ry = y + 6 + i * 5.5
        out.append(_text(x + 3, ry, k, 2.2, extra='fill-opacity="0.7"'))
        out.append(_text(x + 20, ry, v[:42], 2.8))
    if scale:
        # Scale bar: whole metres up to ~60 mm, alternating black and white.
        metres = max(1, math.floor(60 * scale / 1000))
        seg = 1000 / scale
        bx, by = x + 3, y + TITLE_H - 12
        for i in range(metres):
            fill = INK if i % 2 == 0 else "#fff"
            out.append(
                f'<rect class="scale-bar" x="{_f(bx + i * seg)}" y="{_f(by)}" width="{_f(seg)}" '
                f'height="2" fill="{fill}" stroke="{INK}" stroke-width="0.2"/>'
            )
        for i in range(metres + 1):
            out.append(_text(bx + i * seg, by + 5.5, str(i), 2.2, "middle"))
        out.append(_text(bx + metres * seg + 3, by + 2, "m", 2.2))
        # North arrow: plan up turned clockwise by north_deg (see styling/daylight.py).
        nx, ny = x + SIDE - 12, by - 1
        out.append(
            f'<g class="north" transform="translate({_f(nx)} {_f(ny)}) rotate({_f(north_deg)})">'
            f'<circle r="6" {st}/><path d="M 0 -5.5 L 2.4 4 L 0 2.5 L -2.4 4 Z" fill="{INK}"/>'
            + _text(0, -7, "N", 2.8, "middle", 'font-weight="bold"')
            + "</g>"
        )
    return "".join(out)


Table = tuple[list[tuple[str, float]], list[list[str]]]  # (header, width mm), rows


def _table_pages(paper: Paper, table: Table) -> list[str]:
    """Rows paged down the drawing area; cells wrap to their column width."""
    cols, rows = table
    x0, top = MARGIN + 4, MARGIN + 8
    bottom = PAPERS[paper][1] - MARGIN - 4
    size, line = 2.5, 3.6
    st = f'stroke="{INK}" stroke-width="0.2"'
    width = sum(w for _, w in cols)

    def header(y: float) -> str:
        out, x = [], x0
        for name, w in cols:
            out.append(_text(x + 1.5, y, name, 2.8, extra='font-weight="bold"'))
            x += w
        out.append(f'<path d="M {_f(x0)} {_f(y + 2)} H {_f(x0 + width)}" {st}/>')
        return "".join(out)

    pages: list[str] = []
    body, y = [header(top)], top + 2
    for row in rows:
        cells = [
            [
                ln
                for part in cell.split("\n")
                for ln in textwrap.wrap(part, max(4, int(w / (size * 0.55))))
            ]
            or [""]
            for cell, (_, w) in zip(row, cols, strict=True)
        ]
        h = max(len(c) for c in cells) * line + 2
        if y + h > bottom and len(body) > 1:
            pages.append("".join(body))
            body, y = [header(top)], top + 2
        x = x0
        for c, (_, w) in zip(cells, cols, strict=True):
            for i, ln in enumerate(c):
                body.append(_text(x + 1.5, y + line * (i + 1), ln, size))
            x += w
        y += h
        body.append(
            f'<path d="M {_f(x0)} {_f(y)} H {_f(x0 + width)}" {st} stroke-opacity="0.4"/>'
        )
    pages.append("".join(body))
    return pages


# --- sheets -------------------------------------------------------------------------------


def space_plan_svgs(
    r: ResolvedScene,
    project: str,
    variant: str,
    *,
    paper: Paper = "A3",
    scale: int | None = None,
    revision: str = "0",
    day: date | None = None,
    comments: bool = False,
) -> list[str]:
    """The sheets as standalone SVG documents (1 user unit = 1 mm on paper). scale None picks
    1:50 if the plan fits the paper, else 1:100; ValueError if it fits neither. comments: pin
    the review comments, numbered, on the furniture plan."""
    plan = _Plan(r, paper, scale)
    u = plan.u
    finishes = _finishes(r)
    room_names = {room.id: room.label for room in r.rooms}

    # Furniture plan.
    furniture = plan.group(
        _furniture(r, u)
        + _walls(r, u)
        + _openings(r, u)
        + _dimensions(r, u)
        + _room_labels(r, u, lambda _: [])
        + (_comments(r, u) if comments else "")
    )
    categories = sorted(
        {o.category.replace("_", " ") for o in r.scene.objects if o.id in r.poses}
    )
    furniture_legend = _legend(
        paper,
        "Furniture",
        [("", "Items")]
        + [
            (
                f'<rect x="-2" y="-1.5" width="4" height="3" fill="none" stroke="{INK}" stroke-width="0.2"/>',
                c,
            )
            for c in categories
        ]
        + [("", "Dimensions"), ("", "Wall lengths in mm, centreline")],
    )

    # Finishes plan: rooms filled with their floor, finish codes per room.
    codes: dict[str, str] = {}
    for roles in finishes.values():
        for mids in roles.values():
            for mid in mids:
                codes.setdefault(mid, f"M{len(codes) + 1}")
    fills = "".join(
        f'<path d="{_shape_d(room.polygon)}" fill="{r.materials[mid].base_color}" fill-rule="evenodd" stroke="none"/>'
        for room in r.rooms
        if room.polygon is not None
        for mid in finishes.get(room.id, {}).get("floor", [])[:1]
        if mid in r.materials
    )

    finishes_plan = plan.group(
        fills
        + _walls(r, u)
        + _openings(r, u)
        + _room_labels(
            r,
            u,
            lambda rid: [
                " ".join(
                    sorted(
                        {codes[m] for ms in finishes.get(rid, {}).values() for m in ms},
                        key=lambda c: int(c[1:]),
                    )
                )
            ],
        )
    )
    rows: list[tuple[str, str]] = []
    for room in r.rooms:
        if room.id not in finishes:
            continue
        rows.append(("", room.label))
        for role, mids in finishes[room.id].items():
            for mid in mids:
                colour = (
                    r.materials[mid].base_color if mid in r.materials else "#ffffff"
                )
                swatch = f'<rect x="-2.5" y="-1.8" width="5" height="3.6" fill="{colour}" stroke="{INK}" stroke-width="0.2"/>'
                rows.append(
                    (
                        swatch,
                        f"{codes[mid]} {role.replace('_', ' ')}: {_material_name(r, mid)}",
                    )
                )
    finishes_legend = _legend(paper, "Finishes", rows)

    # Lighting plan.
    faint = f'<g opacity="0.35">{_furniture(r, u)}</g>'
    lighting = plan.group(
        faint
        + _walls(r, u)
        + _openings(r, u)
        + _room_labels(r, u, lambda _: [])
        + _lights(r, u)
    )
    counts = {
        k: sum(1 for lt in r.lights.values() if lt.kind == k) for k in LIGHT_KINDS
    }
    lumens = {
        k: sum(lt.lumens for lt in r.lights.values() if lt.kind == k)
        for k in LIGHT_KINDS
    }
    lighting_legend = _legend(
        paper,
        "Lighting",
        [
            (
                _light_symbol(k, 1.0, 4.0),
                f"{LIGHT_LABEL[k]} × {counts[k]}  ({lumens[k]:.0f} lm)",
            )
            for k in LIGHT_KINDS
            if counts[k]
        ]
        or [("", "No lights placed")],
    )

    # Room schedule.
    notes: dict[str, list[str]] = defaultdict(list)
    for w in r.warnings:
        for rid in w.ids:
            if rid in room_names:
                notes[rid].append(w.message)
    objects = defaultdict(int)
    for o in r.scene.objects:
        objects[o.anchor.room_id] += 1
    lights = defaultdict(int)
    for lt in r.lights.values():
        lights[lt.room_id] += 1
    schedule: Table = (
        [("Room", 38), ("Type", 22), ("Area m²", 18), ("Finishes", 130), ("Notes", 90)],
        [
            [
                room.label,
                room.type,
                f"{room.area:.2f}",
                "\n".join(
                    f"{role.replace('_', ' ')}: "
                    + ", ".join(f"{codes[m]} {_material_name(r, m)}" for m in mids)
                    for role, mids in finishes.get(room.id, {}).items()
                ),
                "\n".join(
                    [
                        f"{objects[room.id]} furniture, {lights[room.id]} lights",
                        *notes[room.id],
                    ]
                ),
            ]
            for room in r.rooms
        ]
        + [["Total", "", f"{sum(room.area for room in r.rooms):.2f}", "", ""]],
    )
    if paper == "A4":  # narrower drawing area: shrink the wide columns
        schedule = (
            [(n, w * 0.6 if w > 30 else w) for n, w in schedule[0]],
            schedule[1],
        )

    sheets: list[tuple[str, str, bool]] = [
        ("Furniture plan", furniture + furniture_legend, True),
        ("Finishes plan", finishes_plan + finishes_legend, True),
        ("Lighting plan", lighting + lighting_legend, True),
        *(("Room schedule", body, False) for body in _table_pages(paper, schedule)),
    ]
    if r.warnings:
        warnings: Table = (
            [("Severity", 20), ("Code", 50), ("Message", 210)],
            [[w.severity, w.code, w.message] for w in r.warnings],
        )
        if paper == "A4":
            warnings = ([("Severity", 18), ("Code", 42), ("Message", 120)], warnings[1])
        sheets += [("Warnings", body, False) for body in _table_pages(paper, warnings)]

    pw, ph = PAPERS[paper]
    day = day or date.today()
    out: list[str] = []
    for i, (title, body, is_plan) in enumerate(sheets, 1):
        block = _title_block(
            paper, project, variant, title, i, len(sheets),
            plan.scale if is_plan else None, day, revision, r.scene.north_deg,
        )  # fmt: skip
        frame = (
            f'<rect x="{MARGIN}" y="{MARGIN}" width="{pw - 2 * MARGIN}" height="{ph - 2 * MARGIN}" '
            f'fill="none" stroke="{INK}" stroke-width="0.5"/>'
            f'<path d="M {_f(_side_x(paper))} {MARGIN} V {ph - MARGIN}" stroke="{INK}" stroke-width="0.25"/>'
        )
        out.append(
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{pw}mm" height="{ph}mm" '
            f'viewBox="0 0 {pw} {ph}"><title>{escape(f"{project} - {variant} - {title}")}</title>'
            f'<rect width="{pw}" height="{ph}" fill="#fff"/>{frame}{body}{block}</svg>'
        )
    return out


def to_pdf(svgs: list[str]) -> bytes:
    """One PDF page per SVG, each at the SVG's own paper size."""
    buf = io.BytesIO()
    pdf: list[cairocffi.PDFSurface] = []

    class _Page(cairosvg.surface.PDFSurface):
        # cairosvg writes one surface per SVG; hand it the shared PDF, a new page each time.
        def _create_surface(self, width: float, height: float):  # type: ignore[override]
            if pdf:
                pdf[0].show_page()
                pdf[0].set_size(width, height)
            else:
                pdf.append(cairocffi.PDFSurface(buf, width, height))
            return pdf[0], width, height

    for svg in svgs:
        _Page(cairosvg.parser.Tree(bytestring=svg.encode()), None, 96)
    pdf[0].finish()
    return buf.getvalue()
