"""Region prompting: resolvers turn region-relative tool calls into ops. The VLM is mocked."""

import json
import math
from pathlib import Path

import pytest
from shapely import box

from scaenographia.design.anchors import footprint
from scaenographia.design.ops import AddOpening, AddWall, PlaceObject, RemoveWall
from scaenographia.design.variants import resolve
from scaenographia.placement.solver import load_catalog
from scaenographia.prompting.client import ToolCall
from scaenographia.prompting.context import region_context
from scaenographia.prompting.region import Region, SpatialPrompt
from scaenographia.prompting.resolvers import (
    ResolveError,
    add_opening,
    add_partition,
    partition_line,
    place_object,
    plan_prompt,
    remove_walls,
    set_room_type,
    snap_angles,
)
from scaenographia.prompting.tools import (
    AddOpeningInRegion,
    AddPartition,
    PartitionOpening,
    PlaceObjectInRegion,
    SetRoomTypeInRegion,
)
from scaenographia.scene.models import Room, Scene, Wall

CATALOG = load_catalog()


def _wall(i: str, a, b, kind="exterior") -> Wall:
    return Wall(id=i, a=a, b=b, thickness=0.2, height=2.7, kind=kind)


@pytest.fixture
def base() -> Scene:
    """One 6 x 4 m room; walls run clockwise from the top-left corner."""
    walls = [
        _wall("top", (0, 0), (6, 0)),
        _wall("right", (6, 0), (6, 4)),
        _wall("bottom", (6, 4), (0, 4)),
        _wall("left", (0, 4), (0, 0)),
    ]
    return Scene(
        walls=walls,
        rooms=[Room(id="living", label="Living", type="living", seed=(3, 2))],
    )


def _flat(points):
    return [v for p in points for v in p]


def _apply(base: Scene, ops):
    return resolve(base, ops)


def test_partition_from_a_line_snaps_and_reaches_both_walls(base):
    r = resolve(base, [])
    line = Region(
        kind="line", points=[(3.05, 0.4), (2.98, 3.5)]
    )  # 1.3 degrees off vertical
    [c] = add_partition(
        AddPartition(kind="partition", thickness=None, opening=None), r, line
    )
    [op] = c.ops
    assert isinstance(op, AddWall)
    assert op.wall.a == pytest.approx((3.05, 0.0)) and op.wall.b == pytest.approx(
        (3.05, 4.0)
    )
    assert op.wall.thickness == 0.1 and op.wall.height == 2.7
    after = _apply(base, c.ops)
    assert (
        len([x for x in after.rooms if x.polygon]) == 2
    )  # the partition split the room


def test_partition_from_a_box_runs_along_its_long_axis_with_a_door(base):
    r = resolve(base, [])
    region = Region(kind="box", points=[(0.3, 1.5), (5.7, 2.3)])
    args = AddPartition(
        kind="glass", thickness=None,
        opening=PartitionOpening(type="door", width=None, position="centre"),
    )  # fmt: skip
    [c] = add_partition(args, r, region)
    wall_op, door_op = c.ops
    assert isinstance(wall_op, AddWall) and isinstance(door_op, AddOpening)
    w = wall_op.wall
    assert sorted([w.a, w.b]) == [pytest.approx((0, 1.9)), pytest.approx((6, 1.9))]
    assert w.kind == "glass" and w.thickness == 0.05
    assert door_op.opening.offset == pytest.approx(2.55)  # (6 - 0.9) / 2
    assert not [i for i in _apply(base, c.ops).warnings if i.severity == "error"]


def test_a_square_box_gives_two_candidates(base):
    r = resolve(base, [])
    region = Region(kind="box", points=[(2, 1), (4, 3)])
    cands = add_partition(
        AddPartition(kind="partition", thickness=None, opening=None), r, region
    )
    assert len(cands) == 2
    lines = [(c.ops[0].wall.a, c.ops[0].wall.b) for c in cands]  # type: ignore[union-attr]
    assert {round(a[1] - b[1], 6) == 0 for a, b in lines} == {
        True,
        False,
    }  # one each way


def test_snapping():
    assert _flat(snap_angles([(0, 0), (2, 0.1)])) == pytest.approx(
        [0, 0, math.hypot(2, 0.1), 0]
    )
    # 20 degrees off is a deliberate diagonal and stays
    assert snap_angles([(0, 0), (1, math.tan(math.radians(20)))])[1][1] > 0.3
    walls = [_wall("w", (0, 0), (0, 4)), _wall("v", (5, 0), (5, 4))]
    # one end overshoots a wall by 0.3 m (trimmed back), the other stops 0.4 m short (extended)
    pts, joined = partition_line([(-0.3, 2), (4.6, 2)], walls)
    assert _flat(pts) == pytest.approx([0, 2, 5, 2]) and len(joined) == 2
    # a wall more than EXTEND away is not reached: the end stays free
    pts, joined = partition_line([(1.5, 1), (3, 1)], walls)
    assert _flat(pts) == pytest.approx([1.5, 1, 3, 1]) and not joined


def test_object_fits_the_region_with_clearance(base):
    r = resolve(base, [])
    region = Region(kind="box", points=[(1, 1.5), (3.5, 3.0)])
    fill = PlaceObjectInRegion(category="sofa", reference_object_id=None, fit="fill",
                               against_wall=None, facing="bottom")  # fmt: skip
    [c] = place_object(fill, r, region, CATALOG)
    [op] = c.ops
    assert isinstance(op, PlaceObject)
    assert (op.object.dims.w, op.object.dims.d) == pytest.approx((2.4, 1.4))
    after = _apply(base, c.ops)
    foot = footprint(after.poses[op.object.id], op.object.dims)
    assert box(1, 1.5, 3.5, 3.0).buffer(1e-6).contains(foot)

    small = Region(kind="box", points=[(1, 1.5), (2.5, 2.5)])
    contain = fill.model_copy(update={"fit": "contain"})
    [c] = place_object(contain, r, small, CATALOG)
    dims = c.ops[0].object.dims  # type: ignore[union-attr]
    assert dims.w == pytest.approx(1.4) and dims.d == pytest.approx(0.9 * 1.4 / 2.0)


def test_object_against_the_nearest_wall(base):
    r = resolve(base, [])
    region = Region(kind="box", points=[(1, 0.2), (3, 1.2)])
    args = PlaceObjectInRegion(category="sofa", reference_object_id=None, fit="fill",
                               against_wall="nearest", facing=None)  # fmt: skip
    [c] = place_object(args, r, region, CATALOG)
    obj = c.ops[0].object  # type: ignore[union-attr]
    assert obj.anchor.kind == "wall" and obj.anchor.wall_id == "top"
    assert obj.anchor.offset_m == pytest.approx(2.0)
    assert (obj.dims.w, obj.dims.d) == pytest.approx(
        (1.9, 1.05)
    )  # 1.2 - 0.1 face - 0.05
    after = _apply(base, c.ops)
    pose = after.poses[obj.id]
    assert pose.y == pytest.approx(0.1 + 1.05 / 2) and pose.yaw == pytest.approx(
        0
    )  # faces +y

    with pytest.raises(ResolveError):  # a line is not somewhere to put a sofa
        place_object(args, r, Region(kind="line", points=[(1, 1), (2, 2)]), CATALOG)


def test_a_short_wall_piece_does_not_block_the_wall_beside_it(base):
    """A vectorized wall is often many pieces; the box overhangs a stub it can't use."""
    top = [w for w in base.walls if w.id != "top"]
    split = base.model_copy(update={"walls": [*top, _wall("top-a", (0, 0), (5, 0)),
                                              _wall("top-b", (5, 0), (6, 0))]})  # fmt: skip
    r = resolve(split, [])
    args = PlaceObjectInRegion(category="sofa", reference_object_id=None, fit="contain",
                               against_wall="nearest", facing=None)  # fmt: skip
    [c] = place_object(
        args, r, Region(kind="box", points=[(2, 0.2), (5.05, 1.2)]), CATALOG
    )
    assert c.ops[0].object.anchor.wall_id == "top-a"  # type: ignore[union-attr]


def test_a_stub_the_region_barely_reaches_is_not_offered(base):
    """The box runs 2.9 m along top-a and 0.25 m along top-b: a 0.15 m sofa there is junk."""
    top = [w for w in base.walls if w.id != "top"]
    split = base.model_copy(update={"walls": [*top, _wall("top-a", (0, 0), (4.9, 0)),
                                              _wall("top-b", (4.9, 0), (6, 0))]})  # fmt: skip
    args = PlaceObjectInRegion(category="sofa", reference_object_id=None, fit="contain",
                               against_wall="nearest", facing=None)  # fmt: skip
    region = Region(kind="box", points=[(2, 0.2), (5.15, 1.2)])
    [c] = place_object(args, resolve(split, []), region, CATALOG)
    assert c.ops[0].object.anchor.wall_id == "top-a"  # type: ignore[union-attr]


def test_opening_goes_on_the_wall_the_region_touches(base):
    r = resolve(base, [])
    region = Region(kind="box", points=[(2, -0.2), (3.5, 0.3)])
    args = AddOpeningInRegion(type="window", width=None, position="centre")
    [c] = add_opening(args, r, region)
    o = c.ops[0].opening  # type: ignore[union-attr]
    assert (
        o.wall_id == "top" and o.offset == pytest.approx(2.75 - 0.6) and o.sill == 0.9
    )
    start = add_opening(args.model_copy(update={"position": "start"}), r, region)
    assert start[0].ops[0].opening.offset == pytest.approx(2.0)  # type: ignore[union-attr]

    corner = Region(kind="box", points=[(-0.2, -0.2), (1.5, 1.5)])
    door = AddOpeningInRegion(type="door", width=None, position="centre")
    assert {c.ops[0].opening.wall_id for c in add_opening(door, r, corner)} == {
        "top",
        "left",
    }  # type: ignore[union-attr]


def test_removing_exterior_walls_needs_confirmation(base):
    r = resolve(base, [])
    [c] = remove_walls(r, Region(kind="point", points=[(6.05, 2)]), [])
    assert [op.wall_id for op in c.ops] == ["right"]  # type: ignore[union-attr]
    assert c.confirm and "exterior wall right" in c.confirm
    partition = resolve(
        base, [AddWall(wall=_wall("p", (3, 0), (3, 4), kind="partition"))]
    )
    [c] = remove_walls(partition, Region(kind="line", points=[(2, 2), (4, 2)]), [])
    assert [op.wall_id for op in c.ops] == ["p"] and c.confirm is None  # type: ignore[union-attr]
    assert isinstance(c.ops[0], RemoveWall)


def test_room_type_in_a_new_room_seeds_it(base):
    r = resolve(base, [AddWall(wall=_wall("p", (4, 0), (4, 4), kind="partition"))])
    region = Region(
        kind="point", points=[(5, 2)]
    )  # the part the living room seed is not in
    cands = set_room_type(SetRoomTypeInRegion(type="study"), r, region)
    [c] = cands
    assert c.ops[0].op == "add_room"


def test_context_names_rooms_walls_and_size(base):
    r = resolve(base, [])
    text = region_context(r, box(1, 0.2, 3, 1.2))
    assert "about 2.00 x 1.00 m" in text and "Living (living)" in text
    assert "top exterior" in text and "Free floor" in text


def test_plan_prompt_with_a_mocked_vlm(base, monkeypatch):
    seen = {}

    def fake_call_tools(messages, tools, client=None):
        content = messages[1]["content"]
        seen["text"] = content if isinstance(content, str) else content[0]["text"]
        return [
            ToolCall(
                "add_partition",
                AddPartition(kind="partition", thickness=None, opening=None),
            ),
            ToolCall("furnish_zone", tools[5].args(purpose="reading")),
        ]

    monkeypatch.setattr("scaenographia.prompting.resolvers.call_tools", fake_call_tools)
    r = resolve(base, [])
    prompt = SpatialPrompt(variant_id="v", region=None, text="split this room here",
                           selected_ids=["living"])  # fmt: skip
    plan = plan_prompt(prompt, r, CATALOG, [])
    assert plan.region.kind == "lasso"  # the selected room stands in for a drawn region
    assert "split this room here" in seen["text"] and "Region:" in seen["text"]
    wall, furnish = plan.calls
    assert len(wall.candidates) == 1 and wall.error is None
    assert furnish.error is None and len(furnish.candidates) == 1
    assert "reading zone" in furnish.candidates[0].label


APARTMENT = Path(__file__).parent / "fixtures" / "simple_apartment.json"


def test_region_prompt_endpoint(tmp_path, monkeypatch):
    import fakeredis
    from fastapi.testclient import TestClient

    from scaenographia.api.main import app, get_redis

    monkeypatch.setenv("SCAENOGRAPHIA_DATA", str(tmp_path))
    app.dependency_overrides[get_redis] = fakeredis.FakeRedis
    monkeypatch.setattr(
        "scaenographia.prompting.resolvers.call_tools",
        lambda m, t, client=None: [
            ToolCall("set_room_type", SetRoomTypeInRegion(type="study"))
        ],
    )
    try:
        c = TestClient(app)
        pid = c.post("/projects", json={"name": "flat"}).json()["id"]
        c.post(f"/projects/{pid}/bases", json=json.loads(APARTMENT.read_text()))
        vid = c.post(f"/projects/{pid}/variants", json={"name": "A"}).json()["id"]
        room = c.get(f"/projects/{pid}/variants/{vid}/resolved").json()["rooms"][0]
        seed = room["seed"]
        body = {
            "variant_id": vid,
            "region": {"kind": "point", "points": [seed]},
            "text": "make this a study",
        }
        plan = c.post(f"/projects/{pid}/region-prompt", json=body)
        assert plan.status_code == 200, plan.text
        [call] = plan.json()["calls"]
        ops = call["candidates"][0]["ops"]
        assert (
            c.post(f"/projects/{pid}/variants/{vid}/ops/preview", json=ops).status_code
            == 200
        )
        r = c.post(f"/projects/{pid}/variants/{vid}/ops", json=ops).json()
        assert next(x for x in r["rooms"] if x["id"] == room["id"])["type"] == "study"
        bad = body | {"reference_image_ids": ["../../etc"]}
        assert c.post(f"/projects/{pid}/region-prompt", json=bad).status_code == 422
    finally:
        app.dependency_overrides.clear()


def test_tool_args_survive_how_the_local_model_sends_them():
    """Nulls are dropped before validation, and nested objects may arrive as JSON strings."""
    from scaenographia.prompting.client import _decode_nested, _drop_nulls

    raw = {
        "kind": "glass",
        "thickness": None,
        "opening": '{"type": "door", "width": null, "position": "centre"}',
    }
    args = AddPartition.model_validate(_decode_nested(_drop_nulls(raw), AddPartition))
    assert (
        args.opening is not None
        and args.opening.position == "centre"
        and args.thickness is None
    )
    sofa = {
        "category": "sofa",
        "reference_object_id": None,
        "fit": "contain",
        "against_wall": None,
        "facing": None,
    }
    assert PlaceObjectInRegion.model_validate(_drop_nulls(sofa)).against_wall is None
