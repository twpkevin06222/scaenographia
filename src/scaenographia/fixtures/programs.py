"""Room programs: what furnishes a room type, how pieces relate, and the clearances they need.
They live in programs/<room_type>.yaml (repo root) so they can be edited without code; each
clearance there carries a comment naming its source."""

from functools import cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import Field, model_validator

from scaenographia.scene.models import Model, RoomType

PROGRAMS = Path(__file__).resolve().parents[3] / "programs"
RelationType = Literal["against_wall", "facing", "centred_on", "beside", "near"]


class Relation(Model):
    type: RelationType
    target: str | None = Field(
        default=None, description="Another item's id; none for against_wall."
    )
    min_m: float | str = Field(
        default=0.0,
        description="facing/near/beside: smallest gap between the two, or a clearance name.",
    )
    max_m: float | None = Field(
        default=None, description="facing/near/beside: largest gap."
    )
    weight: float = 1.0


class Item(Model):
    id: str
    category: str = Field(
        description="A catalogue category; its size comes from the catalogue."
    )
    count: int = Field(default=1, ge=1, le=12)
    required: bool = False
    size: tuple[float, float, float] | None = Field(
        default=None, description="w, d, h override."
    )
    front_clearance: str | None = Field(
        default=None,
        description="A clearance name: this deep in front stays free. Pieces related to this one (chairs to a table) may stand in its clearances.",
    )
    side_clearance: str | None = Field(
        default=None, description="A clearance name: this wide at each side."
    )
    back_clearance: str | None = Field(
        default=None, description="A clearance name: this deep behind."
    )
    relations: list[Relation] = Field(default_factory=list)


class Zone(Model):
    items: list[str]
    words: list[str] = Field(
        default_factory=list, description="Purposes that mean this zone."
    )


class Program(Model):
    room_type: RoomType
    items: list[Item]
    clearances: dict[str, float]
    zones: dict[str, Zone] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check(self) -> "Program":
        ids = {i.id for i in self.items}
        for item in self.items:  # a gap named after a clearance takes its value
            for rel in item.relations:
                if isinstance(rel.min_m, str):
                    if rel.min_m not in self.clearances:
                        raise ValueError(f"{item.id}: no clearance named {rel.min_m!r}")
                    rel.min_m = self.clearances[rel.min_m]
        for item in self.items:
            for name in (
                item.front_clearance,
                item.side_clearance,
                item.back_clearance,
            ):
                if name and name not in self.clearances:
                    raise ValueError(f"{item.id}: no clearance named {name!r}")
            for rel in item.relations:
                if rel.type != "against_wall" and rel.target not in ids:
                    raise ValueError(
                        f"{item.id}: {rel.type} needs a target item, not {rel.target!r}"
                    )
        for name, zone in self.zones.items():
            if missing := set(zone.items) - ids:
                raise ValueError(f"zone {name}: no items {sorted(missing)}")
        for need in ("walkway", "door"):
            if need not in self.clearances:
                raise ValueError(f"clearances need {need!r}")
        return self

    def zone_items(self, zone: str | None) -> list[Item]:
        """The zone's items (all of them for None). A relation to an item outside the zone binds
        to a piece of that category already in the room, or is dropped (fixtures/solver.py)."""
        if zone is None:
            return list(self.items)
        want = set(self.zones[zone].items)
        return [i for i in self.items if i.id in want]


@cache
def _load(folder: str, stamp: tuple[tuple[str, float], ...]) -> dict[str, Program]:
    out = {}
    for name, _ in stamp:
        path = Path(folder) / name
        program = Program.model_validate(
            {"room_type": path.stem, **yaml.safe_load(path.read_text())}
        )
        out[program.room_type] = program
    return out


def load_programs(folder: Path = PROGRAMS) -> dict[str, Program]:
    files = sorted(folder.glob("*.yaml"))
    return dict(_load(str(folder), tuple((p.name, p.stat().st_mtime) for p in files)))


def find_zone(
    programs: dict[str, Program], words: str, prefer: str | None
) -> tuple[str, str] | None:
    """(room type, zone) whose name or words appear in `words`; the preferred room type first."""
    text = words.lower()
    order = sorted(programs, key=lambda t: (t != prefer, t))
    for t in order:
        for name, zone in programs[t].zones.items():
            if any(w in text for w in [name.replace("_", " "), *zone.words]):
                return t, name
    return None
