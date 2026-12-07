"""Region tools the LLM may call. Parameters are relative to the region the user drew: none of
them is a coordinate. prompting/resolvers.py turns each call into ops."""

from typing import Annotated, Literal

from pydantic import Field

from scaenographia.prompting.client import Tool
from scaenographia.scene.models import (
    BuiltInFamily,
    Finish,
    Hex,
    MaterialKind,
    Model,
    OpeningType,
    Role,
    RoomType,
    StyleSpec,
    WallKind,
)

Position = Literal["start", "centre", "end"]
PlanSide = Literal["top", "bottom", "left", "right"]


class PlaceObjectInRegion(Model):
    category: str | None = Field(
        default=None,
        description="A catalogue category; null when a reference object is given.",
    )
    reference_object_id: str | None = Field(
        default=None,
        description="An attached reference image's id, for 'a chair like this'.",
    )
    fit: Literal["contain", "fill", "exact"] = Field(
        description="contain: catalogue size, shrunk to fit the region; fill: stretch to "
        "fill the region; exact: catalogue size even if it overflows."
    )
    against_wall: Literal["nearest", "top", "bottom", "left", "right"] | None = Field(
        default=None,
        description="Back against a wall: the nearest one, or the one on that side of the "
        "region as drawn on the plan. null: free-standing.",
    )
    facing: Literal[
        "room_centre", "window", "door", "top", "bottom", "left", "right"
    ] | (None) = Field(
        default=None,
        description="Which way its front faces when free-standing. null: the room centre.",
    )


class PartitionOpening(Model):
    type: OpeningType
    width: Annotated[float, Field(gt=0)] | None = Field(
        default=None, description="Metres; null for the usual width."
    )
    position: Position


class AddPartition(Model):
    kind: WallKind
    thickness: Annotated[float, Field(gt=0)] | None = Field(
        default=None, description="Metres; null for the usual thickness of this kind."
    )
    opening: PartitionOpening | None = None


class RemoveWallsInRegion(Model):
    # The region says which walls; the user confirms structural ones. An empty argument object
    # made the local model's constrained decoding run on for over a minute, hence this field.
    walls: Literal["in_region"]


class AddOpeningInRegion(Model):
    type: OpeningType
    width: Annotated[float, Field(gt=0)] | None = Field(
        default=None, description="Metres; null for the usual width."
    )
    position: Position


class SetRoomTypeInRegion(Model):
    type: RoomType


class FurnishZone(Model):
    """Furnish the region from a room program (programs/<room_type>.yaml)."""

    purpose: str = Field(
        description="What the zone is for, in the user's words: reading, dining, ..."
    )
    program: RoomType | None = Field(
        default=None, description="The room program to use; null: the room's own type."
    )
    zone: str | None = Field(
        default=None,
        description="A zone of that program (seating, media, ...); null: from the purpose.",
    )


class GenerateBuiltIn(Model):
    """A fitted run along the wall the region follows: its modules are laid out for its length."""

    family: BuiltInFamily
    upper: bool = Field(
        default=False, description="Kitchens: wall units above the worktop."
    )


class SetMaterial(Model):
    """A look for surfaces, described: the resolver picks the material, never the model."""

    surfaces: Role | Literal["selected"] = Field(
        description="'selected': the selected surfaces or objects; a role: every surface with "
        "that role in the region's rooms (walls, floor, ...)."
    )
    kind: MaterialKind
    colour: Hex = Field(description="The colour asked for or seen, as #rrggbb.")
    finish: Finish
    pattern: str | None = Field(
        default=None, description="e.g. herringbone, plank, subway; null for plain."
    )


class ApplyStyle(Model):
    scope: Literal["house", "room", "region"] = Field(
        description="house: everywhere; room: the region's room; region: only the surfaces in it."
    )
    style: StyleSpec


class SwapObjectDesign(Model):
    reference_object_id: str = Field(
        description="An attached reference image's id (an object was made from it)."
    )
    which: Literal["selected", "same_in_room"] = Field(
        description="selected: the selected objects; same_in_room: also every object of the "
        "same category in their rooms ('chairs like this')."
    )


Kelvin = Annotated[int, Field(ge=1800, le=6500, description="2700 warm, 3000 warm white, 4000 neutral, 5000+ cool.")]  # fmt: skip
Lumens = Annotated[float, Field(gt=0, le=20000, description="Per fixture; a downlight ~500-800, a pendant ~800-1500.")]  # fmt: skip


class LightGrid(Model):
    kind: Literal["downlight", "pendant"] = "downlight"
    spacing_m: float = Field(ge=0.3, le=5, description="Distance between neighbours.")
    colour_temp_k: Kelvin
    lumens: Lumens
    beam_deg: float = Field(default=60, ge=10, le=120)


class LightsOver(Model):
    kind: Literal["pendant", "downlight"]
    count: int = Field(
        ge=1, le=12, description="Lights over each object, in a row along it."
    )
    over: str = Field(
        description="'selected' for the selected objects, else a furniture category in the "
        "region, e.g. dining_table, kitchen_island, desk."
    )
    colour_temp_k: Kelvin
    lumens: Lumens
    drop_above_m: float | None = Field(
        default=None,
        description="Pendants: fixture height above the object's top; null: 0.75 m.",
    )


class LightStrip(Model):
    under: str | None = Field(
        description="A category the strip runs under (wall_cabinet, shelf, ...); null: along the "
        "wall the region follows."
    )
    height_m: float | None = Field(
        default=None, description="Above the floor; null: 1.45 m (under wall cabinets)."
    )
    colour_temp_k: Kelvin
    lumens_per_m: float = Field(
        gt=0, le=5000, description="An LED strip gives ~300-1000 lm/m."
    )


class PlaceLight(Model):
    kind: Literal["pendant", "downlight", "wall", "floor_lamp", "table_lamp"]
    colour_temp_k: Kelvin
    lumens: Lumens
    beam_deg: float = Field(default=60, ge=10, le=120)


TOOLS = [
    Tool(
        "place_object_in_region",
        "Put one piece of furniture or decor in the region.",
        PlaceObjectInRegion,
    ),
    Tool(
        "add_partition",
        "Build a wall along the drawn line, or across a drawn box along its long side.",
        AddPartition,
    ),
    Tool(
        "remove_walls_in_region", "Remove the walls in the region.", RemoveWallsInRegion
    ),
    Tool(
        "add_opening",
        "Put a door, window or archway in the wall the region touches.",
        AddOpeningInRegion,
    ),
    Tool(
        "set_room_type",
        "Set the type of the room the region is in.",
        SetRoomTypeInRegion,
    ),
    Tool(
        "furnish_zone",
        "Furnish the region for a purpose with several pieces arranged together (a seating "
        "area, a dining set, a bedroom).",
        FurnishZone,
    ),
    Tool(
        "generate_builtin",
        "Fitted furniture along the wall the region follows: a kitchen run, wardrobe, vanity, "
        "shelving, TV unit or window seat.",
        GenerateBuiltIn,
    ),
    Tool(
        "set_material",
        "Change a colour or material: describe it (kind, colour, finish), never name a material.",
        SetMaterial,
    ),
    Tool(
        "apply_style",
        "Restyle the house, a room or the region from the text and photos: describe the look "
        "per role (floor, walls, ...) with colours; never name materials.",
        ApplyStyle,
    ),
    Tool(
        "swap_object_design",
        "Give the selected furniture the design of an object made from a reference image, "
        "keeping where it stands.",
        SwapObjectDesign,
    ),
    Tool(
        "place_light_grid",
        "Downlights (or pendants) on a regular grid over the region.",
        LightGrid,
    ),
    Tool(
        "place_lights_over",
        "A row of lights over each of some furniture (pendants over a table).",
        LightsOver,
    ),
    Tool(
        "place_light_strip",
        "An LED strip along a wall: under cabinets or shelves, or along the region.",
        LightStrip,
    ),
    Tool(
        "place_light",
        "One light at the region (a wall light goes on the nearest wall).",
        PlaceLight,
    ),
]

SYSTEM = """You edit a house plan by calling tools. The user drew a region on the plan; the region
supplies the location, so you never give coordinates. Choose what to do there and its
parameters. Call one tool per requested change, in order. Plan directions (top, bottom, left,
right) are as drawn on the plan.
Colours and materials: describe them (kind, colour as #rrggbb, finish, pattern); you never name
a material. When the user clicked a surface or object ("this wall", "this chair"), use
surfaces "selected". A look from attached photos is apply_style; furniture "like this" photo
is swap_object_design with the photo's id.
Lights: give the colour temperature and lumens a designer would pick when the user does not.
Several pieces arranged together for a purpose (a seating area, a dining set, a reading corner)
are furnish_zone, not repeated place_object_in_region. Fitted units along a wall (kitchen,
wardrobe, vanity, shelving, TV unit, window seat) are generate_builtin.

Furniture categories: {categories}.

{house}"""
