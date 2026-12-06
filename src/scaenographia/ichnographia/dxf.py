"""Resolved scene -> DXF ground plan in metres.

Walls are drawn from the resolved outlines (joins and opening cut-outs included). Given the
base scene, walls are split by status: unchanged walls are as-built, new or changed walls
proposed, and base walls no longer in the scene demolished.
"""

import math
import re
from pathlib import Path

import ezdxf
from ezdxf import units
from ezdxf.enums import TextEntityAlignment
from ezdxf.layouts import Modelspace

from scaenographia.geometry.joins import build_graph
from scaenographia.geometry.walls import footprints, to_shape
from scaenographia.scene.models import Scene, Wall
from scaenographia.scene.resolved import ResolvedScene, Shape

LAYERS = {  # name -> (ACI colour, linetype)
    "WALLS_AS_BUILT": (7, "CONTINUOUS"),
    "WALLS_PROPOSED": (1, "CONTINUOUS"),
    "WALLS_DEMOLISHED": (8, "DASHED"),
    "DOORS": (30, "CONTINUOUS"),
    "WINDOWS": (5, "CONTINUOUS"),
    "ROOMS": (3, "CONTINUOUS"),
    "FURNITURE": (6, "CONTINUOUS"),
    "DIMENSIONS": (2, "CONTINUOUS"),
}
DIM_OFFSET = 0.4  # dimension line distance outside the wall face


def _shape(msp: Modelspace, s: Shape, layer: str) -> None:
    for ring in (s.exterior, *s.holes):
        msp.add_lwpolyline(ring, close=True, dxfattribs={"layer": layer})


def _block_name(category: str, w: float, d: float) -> str:
    return f"{re.sub(r'[^A-Za-z0-9_]', '_', category).upper()}_{w * 1000:.0f}x{d * 1000:.0f}"


def scene_to_dxf(r: ResolvedScene, path: str | Path, base: Scene | None = None) -> None:
    doc = ezdxf.new("R2010", setup=True)
    doc.units = units.M
    doc.header["$MEASUREMENT"] = 1  # metric
    for name, (colour, linetype) in LAYERS.items():
        doc.layers.add(name, color=colour, linetype=linetype)
    msp = doc.modelspace()
    s = r.scene

    before: dict[str, Wall] = {w.id: w for w in base.walls} if base else {}
    for g in r.walls:
        wall = next(w for w in s.walls if w.id == g.wall_id)
        built = not base or before.get(wall.id) == wall
        for piece in g.outline:
            _shape(msp, piece, "WALLS_AS_BUILT" if built else "WALLS_PROPOSED")
    if base:
        gone = [w for w in base.walls if w.id not in {x.id for x in s.walls}]
        feet = footprints(base, build_graph(base.walls))
        for w in gone:
            if w.id in feet:
                _shape(msp, to_shape(feet[w.id]), "WALLS_DEMOLISHED")

    walls = {w.id: w for w in s.walls}
    for og, o in zip(r.openings, s.openings, strict=True):
        if o.type == "window":
            wall = walls[o.wall_id]
            ux, uy = (
                (wall.b[0] - wall.a[0]) / wall.length,
                (wall.b[1] - wall.a[1]) / wall.length,
            )
            nx, ny = -uy * wall.thickness / 2, ux * wall.thickness / 2
            (ax, ay), (bx, by) = og.a, og.b
            frame = [
                (ax + nx, ay + ny),
                (bx + nx, by + ny),
                (bx - nx, by - ny),
                (ax - nx, ay - ny),
            ]
            msp.add_lwpolyline(frame, close=True, dxfattribs={"layer": "WINDOWS"})
            msp.add_line(og.a, og.b, dxfattribs={"layer": "WINDOWS"})  # glazing
        elif og.swing is not None:
            sw = og.swing
            msp.add_arc(
                sw.hinge,
                sw.radius,
                sw.start_deg,
                sw.end_deg,
                dxfattribs={"layer": "DOORS"},
            )
            # The leaf is drawn open, at the arc end that is not the closed position.
            other = og.b if math.dist(sw.hinge, og.a) < 1e-9 else og.a
            closed = math.degrees(
                math.atan2(other[1] - sw.hinge[1], other[0] - sw.hinge[0])
            )
            at_start = abs((closed - sw.start_deg + 180) % 360 - 180) < 1e-6
            open_deg = sw.end_deg if at_start else sw.start_deg
            leaf = (
                sw.hinge[0] + sw.radius * math.cos(math.radians(open_deg)),
                sw.hinge[1] + sw.radius * math.sin(math.radians(open_deg)),
            )
            msp.add_line(sw.hinge, leaf, dxfattribs={"layer": "DOORS"})
        else:  # sliding, pocket, archway: the opening's span on the centreline
            msp.add_line(og.a, og.b, dxfattribs={"layer": "DOORS"})

    for room in r.rooms:
        if room.polygon is None:
            continue
        _shape(msp, room.polygon, "ROOMS")
        size = min(0.25, math.sqrt(room.area) / 10)
        label = f"{room.label}\\P{room.area:.1f} m²"
        msp.add_mtext(
            label, dxfattribs={"layer": "ROOMS", "char_height": size}
        ).set_location(
            room.seed, attachment_point=ezdxf.enums.MTextEntityAlignment.MIDDLE_CENTER
        )

    for obj in s.objects:
        pose = r.poses.get(obj.id)
        if pose is None:
            continue
        name = _block_name(obj.category, obj.dims.w, obj.dims.d)
        if name not in doc.blocks:
            w, d = obj.dims.w / 2, obj.dims.d / 2
            block = doc.blocks.new(name)
            block.add_lwpolyline([(-w, -d), (w, -d), (w, d), (-w, d)], close=True)
            block.add_text(obj.category, height=min(0.15, d / 2)).set_placement(
                (0, 0), align=TextEntityAlignment.MIDDLE_CENTER
            )
        msp.add_blockref(
            name,
            (pose.x, pose.y),
            dxfattribs={"layer": "FURNITURE", "rotation": pose.yaw},
        )

    for wall in s.walls:
        msp.add_aligned_dim(
            p1=wall.a,
            p2=wall.b,
            distance=wall.thickness / 2 + DIM_OFFSET,
            dimstyle="EZDXF",
            dxfattribs={"layer": "DIMENSIONS"},
        ).render()
    doc.saveas(path)
