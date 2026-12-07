"""StyleSpec -> materials, deterministically. The VLM describes a look (kind, colour, finish,
pattern per role); this picks library materials by tag match and CIEDE2000 colour distance, and
where nothing is close enough makes a plain `color` material of the exact colour. It never asks
a model, so the same spec and library always give the same style."""

import hashlib

from pydantic import Field

from scaenographia.scene.models import Material, Model, RoleSpec, Style, StyleSpec
from scaenographia.styling.colour import delta_e_hex

THRESHOLD = (
    10.0  # score (delta-E 2000 plus penalties) under which a material counts as a match
)
FINISH_PENALTY = 4.0  # a matte spec on a gloss material, and so on
PATTERN_PENALTY = 4.0  # asked for herringbone, got plain planks
FINISH_ROUGHNESS = {"matte": 0.85, "satin": 0.45, "gloss": 0.12, "textured": 0.95}
# Kinds that stand in for each other: a painted wall can be plaster, a tile can be ceramic.
SAME_KIND = {"paint": {"paint", "plaster"}, "plaster": {"plaster", "paint"},
             "ceramic": {"ceramic", "tile"}, "tile": {"tile", "ceramic"}}  # fmt: skip


class RoleChoice(Model):
    role: str
    material_id: str
    delta_e: float = Field(description="Colour difference to what was asked for.")
    exact: bool = Field(
        description="A new plain colour: nothing in the library was close."
    )


class MappedStyle(Model):
    style: Style
    new_materials: list[Material] = Field(description="Exact-colour materials to add.")
    choices: list[RoleChoice]


def _finish_of(m: Material) -> str:
    return min(FINISH_ROUGHNESS, key=lambda f: abs(FINISH_ROUGHNESS[f] - m.roughness))


def score(m: Material, spec: RoleSpec) -> float | None:
    """Lower is better; None when the material is the wrong kind."""
    if not SAME_KIND.get(spec.kind, {spec.kind}) & set(m.tags):
        return None
    s = delta_e_hex(m.base_color, spec.colour)
    if spec.finish not in m.tags and _finish_of(m) != spec.finish:
        s += FINISH_PENALTY
    if spec.pattern and spec.pattern.lower() not in m.tags:
        s += PATTERN_PENALTY
    return s


def ranked(
    spec: RoleSpec, library: dict[str, Material]
) -> list[tuple[float, Material]]:
    """Library materials of the right kind under the threshold, best first (ties by id)."""
    found = [
        (s, m)
        for m in library.values()
        if (s := score(m, spec)) is not None and s <= THRESHOLD
    ]
    return sorted(found, key=lambda x: (x[0], x[1].id))


def exact_colour(spec: RoleSpec) -> Material:
    """A plain material of exactly the asked colour; its id is derived, so it is made once."""
    return Material(
        id=f"color-{spec.kind}-{spec.colour[1:]}-{spec.finish}",
        name=f"{spec.colour} {spec.finish} {spec.kind}",
        kind="color", base_color=spec.colour, roughness=FINISH_ROUGHNESS[spec.finish],
        metalness=1.0 if spec.kind == "metal" else 0.0,
        tags=[spec.kind, spec.finish, "plain", *([spec.pattern] if spec.pattern else [])],
        licence="CC0 (plain colour)", source="style mapper: no library material was close",
    )  # fmt: skip


def map_role(
    spec: RoleSpec, library: dict[str, Material]
) -> tuple[Material, float, bool]:
    """The material for one role, its delta-E to the asked colour, and whether it is new."""
    best = ranked(spec, library)
    if best:
        m = best[0][1]
        return m, delta_e_hex(m.base_color, spec.colour), False
    m = exact_colour(spec)
    return m, 0.0, m.id not in library


def map_spec(spec: StyleSpec, library: dict[str, Material]) -> MappedStyle:
    roles: dict[str, str] = {}
    new: dict[str, Material] = {}
    choices = []
    for r in spec.roles:
        if r.role in roles:
            continue  # the first description of a role wins
        m, de, is_new = map_role(r, library)
        roles[r.role] = m.id
        if is_new:
            new[m.id] = m
        choices.append(RoleChoice(role=r.role, material_id=m.id, delta_e=round(de, 2),
                                  exact=m.kind == "color" and m.source.startswith("style mapper")))  # fmt: skip
    digest = hashlib.sha1(spec.model_dump_json().encode()).hexdigest()[:10]
    style = Style(
        id=f"style-{digest}", name=spec.name, roles=roles,  # type: ignore[arg-type]
        palette=spec.palette[:6], tags=[*spec.mood, *spec.furniture][:8], spec=spec,
    )  # fmt: skip
    return MappedStyle(style=style, new_materials=list(new.values()), choices=choices)
