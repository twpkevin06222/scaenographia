"""Region tools the LLM may call. Parameters are relative to the region the user drew: none of
them is a coordinate. prompting/resolvers.py turns each call into ops."""

from typing import Annotated, Literal

from pydantic import Field

from scaenographia.prompting.client import Tool
from scaenographia.scene.models import Model, OpeningType, RoomType, WallKind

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
    purpose: str
    style_id: str | None = None


class SetMaterial(Model):
    surface: Literal["floor", "walls", "wet_wall", "ceiling", "builtin_front"]
    material: str = Field(description="What the user asked for, in words.")


class ApplyStyle(Model):
    style_id: str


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
    Tool("furnish_zone", "Furnish the region for a purpose.", FurnishZone),
    Tool("set_material", "Change the material of the region's surfaces.", SetMaterial),
    Tool("apply_style", "Apply a style to the region's room.", ApplyStyle),
]

SYSTEM = """You edit a house plan by calling tools. The user drew a region on the plan; the region
supplies the location, so you never give coordinates. Choose what to do there and its
parameters. Call one tool per requested change, in order. Plan directions (top, bottom, left,
right) are as drawn on the plan.

Furniture categories: {categories}.

{house}"""
