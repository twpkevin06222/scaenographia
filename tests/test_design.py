from collections import Counter
from pathlib import Path

import ezdxf
import pytest

from scaenographia.design import variants
from scaenographia.design.ops import (
    AddDimension,
    AddOpening,
    AddWall,
    MoveObject,
    MoveWall,
    OpError,
    PlaceObject,
    RemoveDimension,
    RemoveWall,
    RenameRoom,
    RotateObject,
    ScalePlan,
    SetWallKind,
    UpdateOpening,
)
from scaenographia.design.variants import (
    Variant,
    append_op,
    load_variant,
    replay,
    resolve,
)
from scaenographia.geometry import meshes
from scaenographia.ichnographia.dxf import scene_to_dxf
from scaenographia.scene import (
    Dimension,
    Dims,
    Opening,
    RoomAnchor,
    Scene,
    SceneObject,
    Wall,
    WallAnchor,
)

FIXTURE = Path(__file__).parent / "fixtures" / "simple_apartment.json"


@pytest.fixture
def base() -> Scene:
    return Scene.model_validate_json(FIXTURE.read_text())


def _box(oid: str, anchor, w=0.6, d=0.6, h=0.9) -> PlaceObject:
    dims = Dims(w=w, d=d, h=h)
    return PlaceObject(
        object=SceneObject(
            id=oid, category="box", anchor=anchor, dims=dims, source="prompt"
        )
    )


def _codes(r) -> Counter:
    return Counter(w.code for w in r.warnings)


OPS = [
    RenameRoom(room_id="living", label="Lounge"),
    AddWall(wall=Wall(id="n1", a=(1.2, 0), b=(1.2, 4), thickness=0.1, height=2.7)),
    MoveWall(wall_id="p3", a=(0, 3.8), b=(6, 3.8)),
    RotateObject(object_id="table", yaw=90),
]


def test_fixture_resolves_clean(base):
    r = resolve(base, [])
    assert r.warnings == []
    assert {room.id: room.area for room in r.rooms} == pytest.approx(
        {
            "living": 24,
            "kitchen": 18,
            "hall": 8.4,
            "bed2": 9.8,
            "bath": 3.36,
            "bed1": 6.44,
        }
    )
    assert set(r.poses) == {"sofa", "table", "bed_1", "bed_2"}


def test_replay_is_deterministic_and_leaves_base_alone(base):
    before = base.model_dump_json()
    first = resolve(base, OPS).model_dump_json()
    variants._scenes.clear()
    assert (
        resolve(base, OPS).model_dump_json() == first
    )  # same answer without the cache
    assert resolve(base, OPS).model_dump_json() == first  # and with it
    assert base.model_dump_json() == before


def test_undo_replays_from_cached_prefix(base, monkeypatch):
    replay(base, OPS)
    applied = []
    original = MoveWall.apply
    monkeypatch.setattr(
        MoveWall, "apply", lambda self, s: (applied.append(self), original(self, s))
    )
    undone = replay(base, OPS[:-1])
    assert applied == []  # every prefix was cached
    variants._scenes.clear()
    assert replay(base, OPS[:-1]) == undone and len(applied) == 1


def test_variant_jsonl_round_trip(base, tmp_path):
    path = tmp_path / "v1.jsonl"
    variants.save_variant(
        Variant(id="v1", name="Option A", base_version=3, ops=OPS[:2]), path
    )
    for op in OPS[2:]:
        append_op(path, op)
    v = load_variant(path)
    assert (v.id, v.name, v.base_version, v.ops) == ("v1", "Option A", 3, OPS)
    assert len(path.read_text().splitlines()) == 1 + len(OPS)


def test_add_wall_splits_a_room(base):
    split = AddWall(
        wall=Wall(id="n1", a=(1.2, 0), b=(1.2, 4), thickness=0.1, height=2.7)
    )
    before, after = resolve(base, []), resolve(base, [split])
    assert len(after.rooms) == len(before.rooms) + 1
    living = next(r for r in after.rooms if r.id == "living")
    [auto] = [r for r in after.rooms if r.auto]
    assert (auto.type, living.area, auto.area) == (
        "other",
        pytest.approx(19.2),
        pytest.approx(4.8),
    )
    assert _codes(after) == {}


def test_boundary_splits_a_room_but_is_not_built(base):
    line = Wall(
        id="n1", a=(1.2, 0), b=(1.2, 4), thickness=0.02, height=2.7, kind="boundary"
    )
    before, after = resolve(base, []), resolve(base, [AddWall(wall=line)])
    assert len(after.rooms) == len(before.rooms) + 1
    assert "n1" not in {g.wall_id for g in after.walls}
    assert "n1" not in {m.wall_id for m in after.meshes}
    assert after.plan_outline == before.plan_outline
    assert _codes(after) == {}
    door = Opening(
        id="o9", wall_id="n1", type="door", offset=1, width=0.9, height=2.1, sill=0
    )
    with pytest.raises(OpError, match="boundary"):
        replay(base, [AddWall(wall=line), AddOpening(opening=door)])
    # drawn to the walls' faces, not their centrelines (e1 is 0.25 thick, p3 0.1): still splits
    to_faces = line.model_copy(update={"a": (1.2, 0.12), "b": (1.2, 3.95)})
    assert len(resolve(base, [AddWall(wall=to_faces)]).rooms) == len(after.rooms)
    walled = next(o.wall_id for o in base.openings)
    with pytest.raises(OpError, match="doors or windows"):
        replay(base, [SetWallKind(wall_id=walled, kind="boundary")])


def test_anchors_follow_move_wall(base):
    before = resolve(base, []).poses
    r = resolve(base, [MoveWall(wall_id="p3", a=(0, 3.5), b=(6, 3.5))])
    assert (r.poses["sofa"].x, r.poses["sofa"].y) == pytest.approx(
        (before["sofa"].x, before["sofa"].y - 0.5)
    )

    # Moving the east wall drags the corners with it and stretches the partitions that butt into it.
    r = resolve(base, [MoveWall(wall_id="e2", a=(10.5, 0), b=(10.5, 7))])
    walls = {w.id: w for w in r.scene.walls}
    assert (walls["e1"].b, walls["e3"].a, walls["p1"].b) == (
        (10.5, 0),
        (10.5, 7),
        (10.5, 3.5),
    )
    assert r.poses["bed_1"].x == pytest.approx(before["bed_1"].x + 0.5)
    assert r.poses["bed_2"].x == pytest.approx(before["bed_2"].x)  # e1.a did not move
    assert {w.code for w in r.warnings} == {"structural_wall_edited"}


def test_removed_anchor_wall_flags_the_object_and_keeps_it(base):
    r = resolve(base, [RemoveWall(wall_id="p3")])
    assert "sofa" in {o.id for o in r.scene.objects} and "sofa" not in r.poses
    assert _codes(r)["anchor_wall_missing"] == 1
    assert not any(
        o.wall_id == "p3" for o in r.scene.openings
    )  # the archway went with it


def test_validation_catches_a_blocked_door(base):
    # Bedroom 2's door (on p4 at y 1.0-1.9) swings east into the room; put a chest in its way.
    chest = _box(
        "chest", WallAnchor(room_id="bed2", wall_id="p4", side="right", offset_m=1.5)
    )
    r = resolve(base, [chest])
    [issue] = [w for w in r.warnings if w.code == "door_swing_blocked"]
    assert issue.ids == ["d_bed2", "chest"]
    assert 7.2 < issue.at[0] < 8.1 and 1.0 < issue.at[1] < 1.9


def test_validation_catches_a_narrow_walkway(base):
    # The hall is 1.05 m clear; a 0.55 m deep cabinet halfway along leaves 0.5 m.
    cab = _box(
        "cab",
        WallAnchor(room_id="hall", wall_id="s1", side="right", offset_m=3.0),
        w=0.8,
        d=0.55,
    )
    r = resolve(base, [cab])
    [issue] = [w for w in r.warnings if w.code == "walkway_narrow"]
    assert "hall" in issue.ids and "cab" in issue.ids
    assert resolve(base, [cab], walkway_width=0.45).warnings == []


def test_validation_catches_overlaps_windows_and_rooms(base):
    tall = _box(
        "tall",
        WallAnchor(room_id="bed2", wall_id="e1", side="left", offset_m=8.6),
        h=2.0,
    )
    stray = _box(
        "stray", RoomAnchor(room_id="kitchen", u=0.5, v=0.5)
    )  # on the dining table
    off = _box(
        "off", WallAnchor(room_id="kitchen", wall_id="e1", side="left", offset_m=1.0)
    )
    codes = _codes(resolve(base, [tall, stray, off]))
    assert codes["window_blocked"] == 1
    assert codes["object_overlap"] == 2  # stray on the table; tall on bed 2
    assert codes["object_outside_room"] == 1  # "off" stands in the living room


def test_validation_flags_structural_edits(base):
    door = Opening(
        id="d_new", wall_id="s1", type="door", offset=5.0, width=0.9, height=2.1
    )
    r = resolve(
        base, [AddOpening(opening=door), SetWallKind(wall_id="e3", kind="partition")]
    )
    assert {i.ids[0] for i in r.warnings if i.code == "structural_wall_edited"} == {
        "s1",
        "e3",
    }
    removed = [
        i
        for i in resolve(base, [RemoveWall(wall_id="s1")]).warnings
        if i.code == "structural_wall_removed"
    ]
    assert [(i.ids, i.severity) for i in removed] == [(["s1"], "error")]


def test_shortened_wall_flags_its_opening(base):
    r = resolve(base, [MoveWall(wall_id="p3", b=(4.5, 4.0))])  # archway ran to 5.8 m
    assert _codes(r)["opening_off_wall"] == 1


@pytest.mark.parametrize(
    "op",
    [
        RenameRoom(room_id="attic", label="x"),
        AddWall(wall=Wall(id="e1", a=(0, 0), b=(1, 1), thickness=0.1, height=2)),
        AddOpening(
            opening=Opening(
                id="o", wall_id="p1", type="door", offset=2.5, width=0.9, height=2
            )
        ),
        UpdateOpening(opening_id="d_bath", width=-1),
        MoveObject(object_id="ghost", anchor=RoomAnchor(room_id="hall", u=0.5, v=0.5)),
    ],
)
def test_bad_ops_raise(base, op):
    with pytest.raises(OpError):
        replay(base, [op])


def test_meshes_rebuild_only_changed_walls(base, monkeypatch):
    meshes._cache.clear()
    resolve(base, [])
    built = []
    original = meshes._build
    monkeypatch.setattr(
        meshes, "_build", lambda w, f, o: (built.append(w.id), original(w, f, o))[1]
    )
    resolve(base, [MoveWall(wall_id="p3", a=(0, 3.5), b=(6, 3.5))])
    assert built == ["p3"]


def test_dxf_layers(base, tmp_path):
    ops = [
        RemoveWall(wall_id="p2"),
        AddWall(
            wall=Wall(id="n1", a=(7.2, 4.9), b=(10, 4.9), thickness=0.1, height=2.7)
        ),
    ]
    path = tmp_path / "plan.dxf"
    scene_to_dxf(resolve(base, ops), path, base=base)
    doc = ezdxf.readfile(path)
    assert doc.units == ezdxf.units.M
    counts = Counter((e.dxf.layer, e.dxftype()) for e in doc.modelspace())
    assert counts == {
        ("WALLS_AS_BUILT", "LWPOLYLINE"): 19,  # 8 walls, split by their openings
        ("WALLS_PROPOSED", "LWPOLYLINE"): 1,
        ("WALLS_DEMOLISHED", "LWPOLYLINE"): 1,
        ("DOORS", "ARC"): 5,
        ("DOORS", "LINE"): 6,  # 5 open leaves + the archway
        ("WINDOWS", "LWPOLYLINE"): 5,
        ("WINDOWS", "LINE"): 5,
        ("ROOMS", "LWPOLYLINE"): 6,
        ("ROOMS", "MTEXT"): 6,
        ("FURNITURE", "INSERT"): 4,
        ("DIMENSIONS", "DIMENSION"): 9,
    }
    assert {b.name for b in doc.blocks if b.name.startswith("BED")} == {"BED_1400x2000"}


RESOLVED = FIXTURE.with_name("simple_apartment.resolved.json")


def test_web_fixture_is_current(base):
    """The web tests parse this file with their zod schema; regenerate it with
    `just gen-fixtures` after a schema change."""
    resolved = resolve(base, []).model_dump_json(indent=1) + "\n"
    assert RESOLVED.read_text() == resolved, "stale: see the docstring"


def test_dimension_lines_are_ops(base):
    line = Dimension(id="d1", a=(0, 0), b=(2, 0))
    drawn = replay(base, [AddDimension(dimension=line), ScalePlan(factor=1.5)])
    assert [(d.a, d.b) for d in drawn.dimensions] == [((0, 0), (3, 0))]
    assert (
        replay(
            base, [AddDimension(dimension=line), RemoveDimension(dimension_id="d1")]
        ).dimensions
        == []
    )
    with pytest.raises(OpError):
        replay(base, [RemoveDimension(dimension_id="d1")])
