"""Tool schemas for the placement LLM, in OpenAI strict style, plus pydantic models to validate calls.

The schemas are built per scene so that room ids, object ids and categories are enums: vLLM
enforces them while decoding, and the model can only name things that exist. The LLM never
emits coordinates; the solver turns (relation, target) into a pose.

Compass: north is -y (up on the 2D plan), south +y, east +x, west -x.
"""

import json
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

from scaenographia.scene.legacy import Scene

Relation = Literal["against_wall", "center", "facing", "next_to", "around", "corner"]
WALLS = ("n", "s", "e", "w")
CORNERS = ("ne", "nw", "se", "sw")


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _Placed(_Args):
    room_id: str
    relation: Relation
    target: str | None

    @model_validator(mode="after")
    def _target_matches_relation(self):
        need = {"against_wall": WALLS, "corner": CORNERS}.get(self.relation)
        if need and self.target not in need:
            raise ValueError(
                f"relation {self.relation} needs target in {list(need)}, got {self.target!r}"
            )
        if self.relation in ("facing", "next_to", "around") and not self.target:
            raise ValueError(f"relation {self.relation} needs an object id as target")
        if self.relation == "center" and self.target is not None:
            raise ValueError("relation center takes target null")
        return self


class AddObject(_Placed):
    tool: Literal["add_object"] = "add_object"
    category: str
    style: str | None


class MoveObject(_Placed):
    tool: Literal["move_object"] = "move_object"
    object_id: str


class RotateObject(_Args):
    tool: Literal["rotate_object"] = "rotate_object"
    object_id: str
    delta_deg: float


class DeleteObject(_Args):
    tool: Literal["delete_object"] = "delete_object"
    object_id: str


ToolCall = Annotated[
    AddObject | MoveObject | RotateObject | DeleteObject, Field(discriminator="tool")
]
_CALL = TypeAdapter(ToolCall)


def parse_call(
    name: str, arguments: str
) -> AddObject | MoveObject | RotateObject | DeleteObject:
    """Validate one tool call from the LLM; raises ValueError/ValidationError if malformed."""
    args = json.loads(arguments)
    if not isinstance(args, dict):
        raise TypeError(f"{name}: arguments must be a JSON object")
    return _CALL.validate_python({**args, "tool": name})


def _enum(values: list[str], nullable: bool = False) -> dict[str, Any]:
    if nullable:
        return {"type": ["string", "null"], "enum": [*values, None]}
    return {"type": "string", "enum": values}


def _tool(
    name: str, description: str, properties: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": list(
                    properties
                ),  # strict: every field required, optional ones nullable
                "additionalProperties": False,
            },
        },
    }


def build_tools(scene: Scene, categories: list[str]) -> list[dict[str, Any]]:
    rooms = [r.id for r in scene.rooms]
    objects = [o.id for o in scene.objects]
    placement = {
        "room_id": _enum(rooms) | {"description": "Room to place the object in."},
        "relation": _enum(list(Relation.__args__))
        | {
            "description": "against_wall: back to a wall (target n|s|e|w). center: room centre (target null). "
            "facing: in front of an object, turned towards it. next_to: beside an object. around: a seat at a "
            "free place around a table, facing it (use it for each chair of a dining set). For these, target "
            "is an object id, or a category meaning the most recently added object of that category (use "
            "this for objects added earlier in the same request). corner: in a room corner (target ne|nw|se|sw)."
        },
        "target": _enum([*WALLS, *CORNERS, *objects, *categories], nullable=True)
        | {"description": "Argument of the relation; north is up on the plan."},
    }
    tools = [
        _tool(
            "add_object",
            "Add a new piece of furniture from the catalogue.",
            {
                "category": _enum(categories),
                **placement,
                "style": {
                    "type": ["string", "null"],
                    "description": "Optional style words, e.g. 'oak, mid-century'.",
                },
            },
        )
    ]
    if (
        objects
    ):  # an empty enum is invalid, so object tools exist only once there are objects
        obj = {"object_id": _enum(objects)}
        tools += [
            _tool(
                "move_object",
                "Move an existing object to a new place.",
                {**obj, **placement},
            ),
            _tool(
                "rotate_object",
                "Turn an existing object in place.",
                {
                    **obj,
                    "delta_deg": {
                        "type": "number",
                        "description": "Degrees, positive = clockwise as seen from above (on the plan).",
                    },
                },
            ),
            _tool("delete_object", "Remove an existing object.", obj),
        ]
    return tools
