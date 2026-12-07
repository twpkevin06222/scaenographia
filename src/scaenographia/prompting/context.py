"""Compact text the LLM reads about a region and the house around it. It names things and gives
sizes and distances; it never asks the LLM for coordinates."""

from shapely import LineString, Point
from shapely.geometry.base import BaseGeometry

from scaenographia.design.anchors import footprint
from scaenographia.geometry.walls import from_shape
from scaenographia.prompting.region import describe_size
from scaenographia.scene.resolved import ResolvedScene

NEAR = 1.5  # metres: walls, openings and objects this close to the region are listed


def _direction(g: BaseGeometry, p: Point) -> str:
    """Where p lies seen from the region, as drawn on the plan (y down)."""
    c = g.centroid
    dx, dy = p.x - c.x, p.y - c.y
    if abs(dx) >= abs(dy):
        return "right" if dx > 0 else "left"
    return "below" if dy > 0 else "above"


def house_summary(r: ResolvedScene) -> str:
    rooms = [x for x in r.rooms if x.polygon is not None]
    total = sum(x.area for x in rooms)
    lines = [f"House: {len(rooms)} rooms, {total:.1f} m² inside the walls."]
    for x in rooms:
        name = "unlabelled" if x.auto else f"{x.label} ({x.type})"
        lines.append(f"- {x.id}: {name}, {x.area:.1f} m²")
    return "\n".join(lines)


def region_context(
    r: ResolvedScene, g: BaseGeometry, selected_ids: list[str] | None = None
) -> str:
    lines = [f"Region: {describe_size(g)}."]
    if selected_ids:
        lines.append(f"Selected: {', '.join(selected_ids)}.")
        for key in selected_ids:
            surface = r.surfaces.get(key)
            if surface:
                mat = r.materials.get(surface.material_id or "")
                lines.append(
                    f"Surface {key}: role {surface.role or 'none'}, room {surface.room_id or 'outside'}, "
                    f"now {mat.name + ' ' + mat.base_color if mat else 'as modelled'}."
                )
    area = g if g.area > 0 else g.buffer(0.01)

    rooms = []
    for x in r.rooms:
        if x.polygon is None:
            continue
        overlap = from_shape(x.polygon).intersection(area).area
        if overlap > 0:
            share = overlap / area.area
            name = "unlabelled room" if x.auto else f"{x.label} ({x.type})"
            rooms.append(f"{x.id} {name}, {share:.0%} of the region")
    lines.append(
        "Rooms: " + ("; ".join(rooms) if rooms else "none (outside the walls)") + "."
    )

    walls = []
    for w in r.scene.walls:
        line = LineString([w.a, w.b])
        d = line.distance(g)
        if d <= NEAR:
            where = (
                "crosses the region"
                if d == 0
                else f"{d:.2f} m {_direction(g, line.interpolate(0.5, normalized=True))}"
            )
            walls.append(
                f"{w.id} {w.kind} {w.length:.2f} m long, {w.thickness:.2f} m thick, {where}"
            )
    lines.append(
        "Walls nearby: " + ("; ".join(walls) if walls else "none within 1.5 m") + "."
    )

    openings = []
    by_id = {o.id: o for o in r.scene.openings}
    for og in r.openings:
        mid = LineString([og.a, og.b]).interpolate(0.5, normalized=True)
        d = mid.distance(g)
        if d <= NEAR and (o := by_id.get(og.opening_id)):
            openings.append(
                f"{o.id} {o.type} {o.width:.2f} m wide in wall {o.wall_id}, {d:.2f} m away"
            )
    if openings:
        lines.append("Openings nearby: " + "; ".join(openings) + ".")

    inside, taken = [], 0.0
    for o in r.scene.objects:
        pose = r.poses.get(o.id)
        if pose is None:
            continue
        foot = footprint(pose, o.dims)
        if foot.intersects(g):
            inside.append(f"{o.id} {o.category} {o.dims.w:.2f} x {o.dims.d:.2f} m")
            taken += foot.intersection(area).area
    lines.append(
        "Objects in the region: " + ("; ".join(inside) if inside else "none") + "."
    )
    if g.area > 0:
        lines.append(f"Free floor in the region: {max(g.area - taken, 0):.2f} m².")
    return "\n".join(lines)
