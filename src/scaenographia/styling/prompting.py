"""Resolvers for the styling tools: a described look (never a material id) -> ops. Which
surfaces come from the selection or the region; which materials from the deterministic mapper."""

from shapely import LineString
from shapely.geometry.base import BaseGeometry

from scaenographia.design.anchors import footprint
from scaenographia.design.ops import AddMaterial, ApplyStyle, Op, SetMaterial, SetStyle
from scaenographia.geometry.builtins import floor_footprint
from scaenographia.geometry.walls import from_shape
from scaenographia.prompting.region import Region, surface_target
from scaenographia.prompting.resolvers import Candidate, ResolveError
from scaenographia.prompting.tools import ApplyStyle as ApplyStyleTool
from scaenographia.prompting.tools import SetMaterial as SetMaterialTool
from scaenographia.scene.models import Material, Role, RoleSpec
from scaenographia.scene.resolved import ResolvedScene
from scaenographia.styling.colour import delta_e_hex
from scaenographia.styling.library import materials_for
from scaenographia.styling.mapper import exact_colour, map_spec, ranked
from scaenographia.styling.surfaces import surface_roles

ALTERNATIVES = 2  # library matches offered besides the exact colour


def _selected_surfaces(r: ResolvedScene, selected: list[str]) -> list[str]:
    """Surface keys among the selection; a selected object stands for its body."""
    roles = surface_roles(r)
    objects = {o.id for o in r.scene.objects}
    out = [k for k in selected if k in roles]
    out += [f"object:{i}:body" for i in selected if i in objects]
    return list(dict.fromkeys(out))


def _geometry(r: ResolvedScene, key: str) -> BaseGeometry | None:
    target = surface_target(key)
    kind = key.split(":", 1)[0]
    if kind == "wall":
        w = next((w for w in r.scene.walls if w.id == target), None)
        return LineString([w.a, w.b]) if w else None
    if kind in ("floor", "ceiling", "skirting"):
        room = next((x for x in r.rooms if x.id == target), None)
        return from_shape(room.polygon) if room and room.polygon else None
    if kind == "door_frame":
        o = next((o for o in r.openings if o.opening_id == target), None)
        return LineString([o.a, o.b]) if o else None
    if kind == "builtin":
        b = r.builtins.get(target)
        return floor_footprint(b) if b else None
    obj = next((o for o in r.scene.objects if o.id == target), None)
    pose = r.poses.get(target)
    return footprint(pose, obj.dims) if obj and pose else None


def surfaces_in(r: ResolvedScene, g: BaseGeometry) -> list[str]:
    """Surface keys whose wall, room, opening or object the region touches."""
    area = g if g.area > 0 else g.buffer(0.05)
    return [
        k
        for k in surface_roles(r)
        if (geom := _geometry(r, k)) is not None and geom.intersects(area)
    ]


def _rooms_of(r: ResolvedScene, region: Region, selected: list[str]) -> set[str]:
    roles = surface_roles(r)
    rooms = {roles[k][1] for k in _selected_surfaces(r, selected) if roles[k][1]}
    rooms |= {i for i in selected if any(x.id == i for x in r.rooms)}
    if rooms:
        return rooms  # type: ignore[return-value]
    area = region.geometry()
    area = area if area.area > 0 else area.buffer(0.05)
    return {
        x.id for x in r.rooms if x.polygon and from_shape(x.polygon).intersects(area)
    }


def _targets(
    args: SetMaterialTool, r: ResolvedScene, region: Region, selected: list[str]
) -> list[str]:
    if args.surfaces == "selected":
        keys = _selected_surfaces(r, selected)
        if not keys:
            raise ResolveError(
                "select a surface or an object in the 3D view, or say which surfaces (walls, floor, ...)"
            )
        return keys
    rooms = _rooms_of(r, region, selected)
    want: Role = args.surfaces
    keys = [
        k
        for k, (role, room) in surface_roles(r).items()
        if role == want and room in rooms
    ]
    if not keys:
        raise ResolveError(
            f"no {want.replace('_', ' ')} surfaces in that part of the plan"
        )
    return keys


def set_material(
    args: SetMaterialTool, r: ResolvedScene, region: Region, selected: list[str]
) -> list[Candidate]:
    """One candidate per close library material (best first), then the exact colour."""
    keys = _targets(args, r, region, selected)
    library = materials_for(r.scene)
    spec = RoleSpec(
        role="walls",
        kind=args.kind,
        colour=args.colour,
        finish=args.finish,
        pattern=args.pattern,
    )
    options: list[tuple[Material, str]] = [
        (
            m,
            f"{m.name} (colour difference {delta_e_hex(m.base_color, args.colour):.1f})",
        )
        for _, m in ranked(spec, library)[:ALTERNATIVES]
    ]
    exact = exact_colour(spec)
    options.append((exact, f"plain {args.colour} {args.finish}"))
    where = keys[0] if len(keys) == 1 else f"{len(keys)} surfaces"
    out = []
    for m, label in options:
        ops: list[Op] = [] if m.id in library else [AddMaterial(material=m)]
        ops += [SetMaterial(surface=k, material_id=m.id) for k in keys]
        out.append(Candidate(label=f"{where}: {label}", ops=ops))
    return out


def apply_style(
    args: ApplyStyleTool, r: ResolvedScene, region: Region, selected: list[str]
) -> list[Candidate]:
    mapped = map_spec(args.style, materials_for(r.scene))
    style = mapped.style
    ops: list[Op] = [AddMaterial(material=m) for m in mapped.new_materials]
    ops.append(SetStyle(style=style))
    if args.scope == "house":
        ops.append(ApplyStyle(style_id=style.id, scope="house"))
        where = "the house"
    elif args.scope == "room":
        rooms = sorted(_rooms_of(r, region, selected))
        if not rooms:
            raise ResolveError("the region is not in a room")
        ops += [ApplyStyle(style_id=style.id, scope="room", room_id=x) for x in rooms]
        names = {x.id: x.label for x in r.rooms}
        where = ", ".join(names.get(x, x) for x in rooms)
    else:
        keys = _selected_surfaces(r, selected) or surfaces_in(r, region.geometry())
        if not keys:
            raise ResolveError("no surfaces in the region")
        ops.append(ApplyStyle(style_id=style.id, scope="region", surfaces=keys))
        where = f"{len(keys)} surfaces"
    exact = sum(c.exact for c in mapped.choices)
    note = f", {exact} exact colours" if exact else ""
    return [
        Candidate(
            label=f"{style.name} on {where} ({len(mapped.choices)} roles{note})",
            ops=ops,
        )
    ]
