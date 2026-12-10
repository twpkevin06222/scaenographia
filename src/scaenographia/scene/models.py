"""Scene model: the canonical, as-built house plus whatever ops have changed.

Units are metres. Plan coordinates are (x, y); three.js maps plan (x, y) to world (x, z).
Walls (with their openings) and room seed points are canonical; room polygons, object poses
and wall geometry are derived (see scene/resolved.py and design/).
"""

import math
from collections import Counter
from typing import Annotated, Literal, get_args

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator

Point2 = tuple[float, float]
Positive = Annotated[float, Field(gt=0)]

EPS = 1e-9

# boundary: a line that splits rooms (e.g. open-plan kitchen | living) but is not built.
WallKind = Literal[
    "exterior", "structural", "partition", "half_wall", "glass", "boundary"
]
OpeningType = Literal["door", "sliding", "pocket", "window", "archway"]
RoomType = Literal[
    "living",
    "dining",
    "kitchen",
    "bedroom",
    "bathroom",
    "toilet",
    "study",
    "entry",
    "corridor",
    "laundry",
    "balcony",
    "storage",
    "other",
]
Side = Literal["left", "right"]
# What a surface is for; styles assign a material per role (see styling/surfaces.py for how
# each surface key gets its role).
Role = Literal[
    "floor", "walls", "ceiling", "accent_wall", "wet_wall", "skirting", "door_frame",
    "builtin_front", "builtin_top", "hardware", "sanitaryware", "textile",
]  # fmt: skip
ROLES: tuple[Role, ...] = Role.__args__  # type: ignore[attr-defined]
Hex = Annotated[
    str,
    BeforeValidator(lambda v: v.strip().lower() if isinstance(v, str) else v),
    Field(pattern=r"^#[0-9a-f]{6}$", description="sRGB, #rrggbb."),
]


class Model(BaseModel):
    # Defaults are always serialized, so mark them required in the exported schema.
    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )


class Wall(Model):
    id: str
    a: Point2
    b: Point2
    thickness: Positive
    height: Positive
    kind: WallKind = "partition"

    @property
    def length(self) -> float:
        return math.dist(self.a, self.b)

    @model_validator(mode="after")
    def _non_zero_length(self) -> "Wall":
        if self.length <= EPS:
            raise ValueError(f"wall {self.id} has zero length")
        return self


class Opening(Model):
    id: str
    wall_id: str
    type: OpeningType
    offset: Annotated[
        float,
        Field(
            ge=0, description="Distance along the wall from wall.a to the near jamb."
        ),
    ]
    width: Positive
    height: Positive
    sill: Annotated[
        float,
        Field(ge=0, description="Height of the opening's bottom above the floor."),
    ] = 0.0
    hinge_side: Annotated[
        Side,
        Field(
            description="Standing on the side the door swings into, facing the wall: "
            "the jamb the leaf hangs on."
        ),
    ] = "left"
    opens: Annotated[
        Literal["in", "out"],
        Field(
            description="in: swings to the wall's left side (left of a->b); out: to its right."
        ),
    ] = "in"


class Room(Model):
    """A room is a seed point; its polygon is the wall face the seed lands in."""

    id: str
    label: str
    type: RoomType = "other"
    seed: Point2
    style_id: str | None = Field(
        default=None, description="Overrides the house style here."
    )


class WallAnchor(Model):
    kind: Literal["wall"] = "wall"
    room_id: str
    wall_id: str
    side: Annotated[Side, Field(description="Side of the wall, looking from a to b.")]
    offset_m: Annotated[
        float,
        Field(
            description="Distance from wall.a to the object's centre, along the wall."
        ),
    ]
    distance_from_wall_m: Annotated[
        float,
        Field(ge=0, description="Gap between the wall face and the object's back."),
    ] = 0.0
    yaw_rel: Annotated[
        float, Field(description="Degrees CCW from facing straight out of the wall.")
    ] = 0.0


class RoomAnchor(Model):
    kind: Literal["room"] = "room"
    room_id: str
    u: Annotated[float, Field(description="0..1 across the room's x extent.")]
    v: Annotated[float, Field(description="0..1 across the room's y extent.")]
    yaw: Annotated[float, Field(description="Degrees CCW; 0 faces plan +y.")] = 0.0


Anchor = Annotated[WallAnchor | RoomAnchor, Field(discriminator="kind")]


class Dims(Model):
    """Object box: w along its local x, d along its local y (front faces +y), h up."""

    w: Positive
    d: Positive
    h: Positive


class SceneObject(Model):
    """Its pose is derived from the anchor (which also holds its rotation), so it follows
    wall edits."""

    id: str
    category: str
    asset_id: str | None = None
    anchor: Anchor
    dims: Dims
    source: Literal["plan", "prompt", "reference", "solver"]


class Annotation(Model):
    """A review comment pinned to a plan position, or to an object (then it follows the object,
    and falls back to `position`, where it was pinned, once the object is gone)."""

    id: str
    position: Point2
    text: str
    status: Literal["open", "resolved"] = "open"
    object_id: str | None = None


class Dimension(Model):
    """A dimension line drawn on the plan, a to b, labelled with its length."""

    id: str
    a: Point2
    b: Point2


class MaterialMaps(Model):
    """Texture paths relative to the repo (assets/...), glTF conventions (normal map: OpenGL)."""

    base_color: str | None = None
    normal: str | None = None
    roughness: str | None = None
    metalness: str | None = None
    ao: str | None = None


class BakeSource(Model):
    """One approved render that went into a baked texture."""

    render_id: str
    output_id: str
    image: str = Field(description="Project path of the render image.")
    share: float = Field(ge=0, le=1, description="Its share of the blended texels.")


class BakeProvenance(Model):
    """Where a baked texture came from, so it can be checked, redone or undone."""

    surface: str = Field(description="Surface key it was baked for.")
    fallback_material_id: str | None = Field(
        description="What the surface had before: shown where no render saw it, and by the "
        "viewer's materials mode."
    )
    sources: list[BakeSource]
    coverage: float = Field(
        ge=0, le=1, description="Share of the surface's texels some render saw."
    )
    texels_per_m: float
    created: str = Field(description="ISO time of the bake.")


class Material(Model):
    """pbr: textured, its base_color the texture's mean (what colour matching uses); color: a
    plain colour; baked: textures with lighting baked in (renders, projections)."""

    id: str
    name: str
    kind: Literal["pbr", "color", "baked"]
    base_color: Hex
    maps: MaterialMaps = Field(default_factory=MaterialMaps)
    roughness: float = Field(0.8, ge=0, le=1)
    metalness: float = Field(0.0, ge=0, le=1)
    uv_scale_m: float = Field(
        default=1.0, gt=0, description="Metres one texture repeat covers."
    )
    tags: list[str] = Field(default_factory=list)
    licence: str
    source: str
    uv_rect: tuple[float, float, float, float] | None = Field(
        None,
        description="baked: the texture covers this rectangle of the surface's UVs in metres "
        "(u0, v0, u1, v1) once, clamped at its edges; null: it repeats every uv_scale_m. Row 0 "
        "of the image is v1.",
    )
    provenance: BakeProvenance | None = None


MaterialKind = Literal[
    "wood", "tile", "stone", "concrete", "plaster", "paint", "fabric", "leather", "metal",
    "ceramic", "glass",
]  # fmt: skip
Finish = Literal["matte", "satin", "gloss", "textured"]


class RoleSpec(Model):
    """What a role should look like, in words a VLM can give: never a material id."""

    role: Role
    kind: MaterialKind
    colour: Hex
    finish: Finish = "matte"
    pattern: str | None = Field(
        None,
        description="e.g. herringbone, plank, subway, hex, terrazzo; null for plain.",
    )


class StyleSpec(Model):
    """A look described from reference photos and text, before any material is chosen."""

    name: str
    palette: list[Hex] = Field(description="3-6 main colours, most used first.")
    roles: list[RoleSpec]
    furniture: list[str] = Field(
        default_factory=list,
        description="Furniture language: forms, woods, legs, fabrics.",
    )
    mood: list[str] = Field(
        default_factory=list, description="Mood tags, e.g. calm, warm."
    )
    lighting: list[str] = Field(
        default_factory=list, description="Lighting hints, e.g. warm 2700K, indirect."
    )


class Style(Model):
    id: str
    name: str
    roles: dict[Role, str] = Field(description="Role -> material id.")
    palette: list[Hex] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    spec: StyleSpec | None = Field(
        None, description="What it was mapped from, to edit."
    )


LightKind = Literal["pendant", "downlight", "wall", "floor_lamp", "table_lamp", "strip"]
LIGHT_KINDS: tuple[LightKind, ...] = get_args(LightKind)


class Light(Model):
    """A luminaire. Its anchor places it like an object, so it follows wall edits; a strip's
    anchor is its middle and it runs along the anchor's wall."""

    id: str
    kind: LightKind
    anchor: Anchor
    height_m: float | None = Field(
        default=None,
        ge=0,
        description="Fixture height above the floor; None: its kind's default (downlights on "
        "the ceiling, pendants 0.8 m below it, strips 1.45 m: under wall cabinets).",
    )
    colour_temp_k: int = Field(default=3000, ge=1000, le=10000)
    lumens: float = Field(default=800, gt=0)
    beam_deg: float = Field(default=60, gt=0, le=180)
    length_m: float = Field(
        default=0, ge=0, description="Strips: their length; else 0."
    )
    fixture_asset_id: str | None = None


BuiltInFamily = Literal[
    "kitchen", "wardrobe", "vanity", "shelving", "tv_unit", "window_seat"
]
BUILTIN_FAMILIES: tuple[BuiltInFamily, ...] = get_args(BuiltInFamily)


class BuiltInModule(Model):
    kind: str = Field(
        description="One of its family's module kinds (fixtures/constants.py)."
    )
    width: Positive


class BuiltInRun(Model):
    """A fitted run of modules along one face of a wall, from start_m to start_m + length_m
    (measured from wall.a). Its modules fill the length exactly (fillers take the rest);
    fixtures/builtins.py lays them out, and again when the length changes."""

    id: str
    family: BuiltInFamily
    room_id: str
    wall_id: str
    side: Side = Field(description="Face of the wall, looking from a to b.")
    start_m: float = Field(ge=0)
    length_m: Positive
    modules: list[BuiltInModule]
    upper: bool = Field(
        default=False, description="Kitchens: wall units above the base run."
    )


class Site(Model):
    """Where the house is, for the sun."""

    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180, description="Degrees east.")
    timezone: str = Field(default="UTC", description="IANA, e.g. Europe/Vienna.")

    @model_validator(mode="after")
    def _check_timezone(self) -> "Site":
        from zoneinfo import ZoneInfo

        try:
            ZoneInfo(self.timezone)
        except (KeyError, ValueError) as e:
            raise ValueError(f"unknown timezone {self.timezone!r}") from e
        return self


class Scene(Model):
    units: Literal["m"] = "m"
    north_deg: float = 0.0
    walls: list[Wall] = Field(default_factory=list)
    openings: list[Opening] = Field(default_factory=list)
    rooms: list[Room] = Field(default_factory=list)
    objects: list[SceneObject] = Field(default_factory=list)
    annotations: list[Annotation] = Field(default_factory=list)
    dimensions: list[Dimension] = Field(default_factory=list)
    materials: list[Material] = Field(default_factory=list)
    styles: list[Style] = Field(default_factory=list)
    house_style: str | None = None
    surface_materials: dict[str, str] = Field(
        default_factory=dict,
        description="Surface key -> material id: overrides any style.",
    )
    surface_styles: dict[str, str] = Field(
        default_factory=dict,
        description="Surface key -> style id, from a style applied to a region.",
    )
    surface_roles: dict[str, Role] = Field(
        default_factory=dict, description="Surface key -> role, e.g. an accent wall."
    )
    lights: list[Light] = Field(default_factory=list)
    builtins: list[BuiltInRun] = Field(default_factory=list)
    site: Site | None = None
    version: int = 1

    @model_validator(mode="after")
    def _check_references(self) -> "Scene":
        # Only what no op may ever produce; states an edit can legitimately reach (an opening
        # past a shortened wall, an anchor to a removed wall) are validation warnings instead.
        groups = (
            self.walls,
            self.openings,
            self.rooms,
            self.objects,
            self.annotations,
            self.dimensions,
            self.lights,
            self.builtins,
        )
        ids = [x.id for group in groups for x in group]
        dupes = sorted(i for i, n in Counter(ids).items() if n > 1)
        if dupes:
            raise ValueError(f"duplicate ids: {dupes}")
        walls = {w.id for w in self.walls}
        for o in self.openings:
            if o.wall_id not in walls:
                raise ValueError(f"opening {o.id} references unknown wall {o.wall_id}")
        return self


class Project(Model):
    id: str
    name: str
    scene: Scene = Field(default_factory=Scene)
