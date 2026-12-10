"""Variants: named op logs over one base scene, stored as JSONL, resolved by replay.

A variant file is one JSON header line ({"id", "name", "base_version"}) followed by one op per
line, so appending an op is appending a line. replay() caches every intermediate scene under
a hash of (base, ops[:i]), so undo (dropping the last op) or a sibling variant that shares a
prefix replays only what differs.
"""

import hashlib
from collections import OrderedDict
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from pydantic import Field, TypeAdapter

from scaenographia.design.anchors import resolve_poses
from scaenographia.design.ops import Op, ScalePlan, TidyWalls
from scaenographia.design.rooms import derive_rooms
from scaenographia.design.validate import WALKWAY_WIDTH, validate
from scaenographia.geometry.builtins import resolve_builtins
from scaenographia.geometry.joins import build_graph
from scaenographia.geometry.meshes import wall_mesh
from scaenographia.geometry.openings import opening_geometry
from scaenographia.geometry.walls import footprints, wall_geometry
from scaenographia.scene.models import Model, Scene
from scaenographia.scene.resolved import ResolvedScene
from scaenographia.styling.lighting import resolve_lights
from scaenographia.styling.surfaces import resolve_surfaces

OP = TypeAdapter[Op](Op)
CACHE_SIZE = 512
_scenes: OrderedDict[str, Scene] = OrderedDict()


Point3 = tuple[float, float, float]


class SavedView(Model):
    """A named camera of the 3D view, in plan metres with z up (x, y on the plan, z height),
    so renders and exports can use it without knowing three.js's axes."""

    name: str = Field(min_length=1, max_length=100)
    eye: Point3
    target: Point3
    fov_deg: float = Field(50.0, gt=1, lt=170)


class Variant(Model):
    id: str
    name: str
    base_version: int
    views: list[SavedView] = Field(default_factory=list)
    ops: list[Op] = Field(default_factory=list)


def save_variant(v: Variant, path: Path) -> None:
    header = v.model_dump_json(exclude={"ops"})
    lines = [header, *(OP.dump_json(op).decode() for op in v.ops)]
    tmp = path.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(path)


def load_variant(path: Path) -> Variant:
    header, *ops = path.read_text().splitlines()
    v = Variant.model_validate_json(header)
    v.ops = [OP.validate_json(line) for line in ops if line.strip()]
    return v


def append_op(path: Path, op: Op) -> None:
    with path.open("a") as f:
        f.write(OP.dump_json(op).decode() + "\n")


def _prefix_keys(base: Scene, ops: list[Op]) -> list[str]:
    h = hashlib.sha256(base.model_dump_json().encode())
    keys = [h.hexdigest()]
    for op in ops:
        h.update(b"\n" + OP.dump_json(op))
        keys.append(h.hexdigest())
    return keys


def replay(base: Scene, ops: list[Op]) -> Scene:
    """The scene after applying ops to base in order; base is never modified."""
    keys = _prefix_keys(base, ops)
    start = next((i for i in range(len(ops), 0, -1) if keys[i] in _scenes), 0)
    scene = (_scenes[keys[start]] if start else base).model_copy(deep=True)
    if start:
        _scenes.move_to_end(keys[start])
    for i in range(start, len(ops)):
        ops[i].apply(scene)
        _scenes[keys[i + 1]] = scene.model_copy(deep=True)
        if len(_scenes) > CACHE_SIZE:
            _scenes.popitem(last=False)
    return scene


def as_built(base: Scene, ops: list[Op]) -> Scene:
    """The base as calibrated: scale_plan and tidy_walls correct the drawing, not the house, so
    walls they only rescaled or tidied still count as as-built (for structural warnings and the
    DXF layers)."""
    # a tidy may also move walls drawn later, which are not as-built
    built = {w.id for w in base.walls}
    scales: list[Op] = [
        op.model_copy(update={"walls": [w for w in op.walls if w.id in built],
                              "removed": [i for i in op.removed if i in built]})
        if isinstance(op, TidyWalls) else op
        for op in ops if isinstance(op, ScalePlan | TidyWalls)
    ]  # fmt: skip
    return replay(base, scales) if scales else base


def resolve(
    base: Scene, ops: list[Op], walkway_width: float = WALKWAY_WIDTH
) -> ResolvedScene:
    """replay(base, ops) with its derived rooms, poses, wall geometry and warnings."""
    scene = replay(base, ops)
    g = build_graph(scene.walls)
    rooms, room_issues = derive_rooms(scene, g)
    poses, pose_issues = resolve_poses(scene, rooms)
    feet = footprints(scene)
    walls, outline = wall_geometry(scene, feet)
    by_wall = {w.id: w for w in scene.walls}
    openings = [opening_geometry(o, by_wall[o.wall_id]) for o in scene.openings]
    meshes = [
        wall_mesh(by_wall[wid], foot, [o for o in scene.openings if o.wall_id == wid])
        for wid, foot in feet.items()
    ]
    resolved = ResolvedScene(
        scene=scene,
        rooms=rooms,
        poses=poses,
        walls=walls,
        plan_outline=outline,
        openings=openings,
        meshes=meshes,
        warnings=room_issues + pose_issues,
    )
    resolved.builtins, issues = resolve_builtins(scene)
    resolved.warnings += issues
    resolved.warnings += validate(resolved, as_built(base, ops), walkway_width)
    resolved.surfaces, resolved.materials, issues = resolve_surfaces(resolved)
    resolved.warnings += issues
    resolved.lights, issues = resolve_lights(resolved.scene, resolved.rooms)
    resolved.warnings += issues
    return resolved


class Changes(Model):
    added: list[str] = Field(default_factory=list)
    removed: list[str] = Field(default_factory=list)
    changed: list[str] = Field(default_factory=list)


class SceneDiff(Model):
    """What b has that a has not, per kind of item, by id."""

    walls: Changes
    openings: Changes
    rooms: Changes
    objects: Changes
    annotations: Changes


class _Item(Protocol):
    @property
    def id(self) -> str: ...


def _changes(old: Sequence[_Item], new: Sequence[_Item]) -> Changes:
    before = {x.id: x for x in old}
    after = {x.id: x for x in new}
    return Changes(
        added=[k for k in after if k not in before],
        removed=[k for k in before if k not in after],
        changed=[k for k in after if k in before and after[k] != before[k]],
    )


def diff(a: Scene, b: Scene) -> SceneDiff:
    return SceneDiff(
        walls=_changes(a.walls, b.walls),
        openings=_changes(a.openings, b.openings),
        rooms=_changes(a.rooms, b.rooms),
        objects=_changes(a.objects, b.objects),
        annotations=_changes(a.annotations, b.annotations),
    )
