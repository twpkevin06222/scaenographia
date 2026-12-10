"""Surfaces and the style hierarchy.

Every surface has a key and a role:
- wall:<id>:a and wall:<id>:b, the wall's two faces: a is left of the wall looking from its end a
  to its end b, b is right; role wet_wall where the face is in a bathroom, toilet or laundry,
  else walls;
- floor:<room>, ceiling:<room>, skirting:<room>;
- door_frame:<opening> for doors;
- builtin:<id>:front and builtin:<id>:top for built-in runs (fronts, worktops);
- object:<id>:body for every object; its role comes from its category (sofas: textile, toilets:
  sanitaryware, wardrobes: builtin_front, ...), and an object without one (a table) only
  changes when its surface is given a material: styles leave it as modelled.
A surface's role can be overridden (scene.surface_roles), e.g. to make an accent wall.

resolve_material walks: surface override -> surface style (a style applied to a region) ->
room style -> house style -> the default style; for accent and wet walls, then again as plain
walls. A role no level maps keeps the model's look (None).
"""

from shapely import Point, Polygon

from scaenographia.scene.models import Material, Role, Scene, Style
from scaenographia.scene.resolved import (
    DerivedRoom,
    Issue,
    ResolvedScene,
    ResolvedSurface,
    SurfaceSource,
)
from scaenographia.styling.library import DEFAULT_STYLE, materials_for, styles_for

WET_ROOMS = {"bathroom", "toilet", "laundry"}
DOORS = {"door", "sliding", "pocket"}
OBJECT_ROLES: dict[str, Role] = {
    **dict.fromkeys(
        [
            "sofa",
            "armchair",
            "lounge_chair",
            "bed_double",
            "bed_single",
            "stool",
            "bench",
        ],
        "textile",
    ),
    **dict.fromkeys(["toilet", "sink", "bathtub", "shower"], "sanitaryware"),
    **dict.fromkeys(
        [
            "wardrobe",
            "cabinet",
            "dresser",
            "bookshelf",
            "tv_stand",
            "console_table",
            "shelf",
        ],
        "builtin_front",
    ),
}
FALLBACK: dict[Role, Role] = {"accent_wall": "walls", "wet_wall": "walls"}


def _room_at(rooms: list[DerivedRoom], x: float, y: float) -> DerivedRoom | None:
    p = Point(x, y)
    for r in rooms:
        if r.polygon and Polygon(r.polygon.exterior, r.polygon.holes).covers(p):
            return r
    return None


def surface_roles(r: ResolvedScene) -> dict[str, tuple[Role | None, str | None]]:
    """Every surface key -> (its derived role, the room it faces)."""
    s = r.scene
    out: dict[str, tuple[Role | None, str | None]] = {}
    for room in r.rooms:
        if room.polygon:
            for kind in ("floor", "ceiling", "skirting"):
                out[f"{kind}:{room.id}"] = (kind, room.id)  # type: ignore[assignment]
    walls = {w.id: w for w in s.walls}
    faces: dict[str, DerivedRoom | None] = {}
    for w in s.walls:
        (ax, ay), (bx, by) = w.a, w.b
        ux, uy = (bx - ax) / w.length, (by - ay) / w.length
        mx, my, k = (ax + bx) / 2, (ay + by) / 2, w.thickness / 2 + 0.05
        for side, sign in (("a", 1), ("b", -1)):  # left normal is (-uy, ux)
            room = _room_at(r.rooms, mx - uy * k * sign, my + ux * k * sign)
            faces[f"{w.id}:{side}"] = room
            wet = room is not None and room.type in WET_ROOMS
            out[f"wall:{w.id}:{side}"] = (
                "wet_wall" if wet else "walls",
                room and room.id,
            )
    for o in s.openings:
        if o.type in DOORS and o.wall_id in walls:
            room = faces.get(f"{o.wall_id}:a") or faces.get(f"{o.wall_id}:b")
            out[f"door_frame:{o.id}"] = ("door_frame", room and room.id)
    for run in s.builtins:
        out[f"builtin:{run.id}:front"] = ("builtin_front", run.room_id)
        out[f"builtin:{run.id}:top"] = ("builtin_top", run.room_id)
    for obj in s.objects:
        # A model made from a reference photo is there for its look: styles leave it as modelled.
        # shortcut: keyed on source, so a reference asset swapped onto another object still gets
        # styled; key on the asset's catalogue provenance if that comes up.
        role = None if obj.source == "reference" else OBJECT_ROLES.get(obj.category)
        out[f"object:{obj.id}:body"] = (role, obj.anchor.room_id)
    for key, role in s.surface_roles.items():
        if key in out:
            out[key] = (role, out[key][1])
    return out


def resolve_material(
    key: str,
    role: Role | None,
    room_id: str | None,
    scene: Scene,
    styles: dict[str, Style],
) -> tuple[str | None, SurfaceSource]:
    if key in scene.surface_materials:
        return scene.surface_materials[key], "override"
    if role is None:
        return None, "none"
    room = next((x for x in scene.rooms if x.id == room_id), None)
    levels = [
        ("surface_style", scene.surface_styles.get(key)),
        ("room", room.style_id if room else None),
        ("house", scene.house_style),
        ("default", DEFAULT_STYLE),
    ]
    # The nearer style wins, with its fallback role: a house style's walls beat the default's
    # accent wall.
    for source, style_id in levels:
        style = styles.get(style_id) if style_id else None
        for want in (role, FALLBACK.get(role)):
            if want and style and want in style.roles:
                return style.roles[want], source
    return None, "none"


def resolve_surfaces(
    r: ResolvedScene,
) -> tuple[dict[str, ResolvedSurface], dict[str, Material], list[Issue]]:
    scene = r.scene
    styles, library = styles_for(scene), materials_for(scene)
    surfaces: dict[str, ResolvedSurface] = {}
    used: dict[str, Material] = {}
    issues: list[Issue] = []
    for style_id in {
        scene.house_style,
        *(x.style_id for x in scene.rooms),
        *scene.surface_styles.values(),
    }:
        if style_id and style_id not in styles:
            issues.append(Issue(code="style_missing", message=f"style {style_id!r} is not in the library",
                                ids=[], at=None))  # fmt: skip
    for key, (role, room_id) in surface_roles(r).items():
        mid, source = resolve_material(key, role, room_id, scene, styles)
        if mid is not None and mid not in library:
            issues.append(Issue(code="material_missing", message=f"material {mid!r} for {key} is not in the library",
                                ids=[key.split(":")[1]], at=None))  # fmt: skip
            mid, source = None, "none"
        if mid is not None:
            used[mid] = library[mid]
            prov = library[mid].provenance
            if prov and prov.fallback_material_id in library:
                used[prov.fallback_material_id] = library[prov.fallback_material_id]
        surfaces[key] = ResolvedSurface(
            role=role, room_id=room_id, material_id=mid, source=source
        )
    return surfaces, used, issues
