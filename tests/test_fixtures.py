"""Built-in runs (layout, geometry, ops, the generate_builtin tool) and zone furnishing (programs,
the solver, the furnish_zone tool) on rooms of several shapes."""

import math
from pathlib import Path

import pytest
from shapely import Polygon

from scaenographia.design.ops import OpError
from scaenographia.design.variants import OP, resolve
from scaenographia.fixtures.builtins import FILLER, LayoutError, check, layout
from scaenographia.fixtures.constants import FAMILIES
from scaenographia.fixtures.programs import Program, load_programs
from scaenographia.fixtures.solver import SolveError, solve
from scaenographia.geometry.builtins import module_footprint
from scaenographia.geometry.walls import from_shape
from scaenographia.objects.catalog import load_catalog
from scaenographia.prompting.client import ToolCall
from scaenographia.prompting.region import Region
from scaenographia.prompting.resolvers import ResolveError, resolve_call
from scaenographia.prompting.tools import FurnishZone, GenerateBuiltIn
from scaenographia.scene.models import BUILTIN_FAMILIES, Scene

FIXTURE = Path(__file__).parent / "fixtures" / "simple_apartment.json"
CATALOG = load_catalog()


@pytest.fixture
def base() -> Scene:
    return Scene.model_validate_json(FIXTURE.read_text())


LENGTHS = [0.6, 1.2, 1.8, 2.4, 3.0, 3.6, 4.33, 5.0]


def _std(family: str, kind: str, width: float) -> bool:
    return kind == FILLER or any(
        abs(width - w) < 1e-9 for w in FAMILIES[family].modules[kind].widths
    )


# Layout -----------------------------------------------------------------------------------


@pytest.mark.parametrize("family", BUILTIN_FAMILIES)
def test_every_family_fills_its_run_exactly_with_standard_widths(family):
    for length in [x for x in LENGTHS if x >= FAMILIES[family].min_length]:
        modules = layout(family, length)
        assert sum(m.width for m in modules) == pytest.approx(length, abs=1e-6)
        assert all(_std(family, m.kind, m.width) for m in modules), modules
        assert check(family, length, modules) is None
        fillers = [m.width for m in modules if m.kind == FILLER]
        assert all(
            w < 0.3 for w in fillers
        )  # only the remainder no standard width covers
        assert layout(family, length) == modules  # deterministic


def test_kitchen_keeps_sink_and_hob_apart_and_drops_extras_when_short():
    run = layout("kitchen", 3.6)
    kinds = [m.kind for m in run]
    assert kinds.count("sink") == 1 and kinds.count("hob") == 1
    i, j = kinds.index("sink"), kinds.index("hob")
    between = sum(m.width for m in run[i + 1 : j] if m.kind != "dishwasher")
    assert between >= 0.6  # landing space between them
    short = [m.kind for m in layout("kitchen", 1.8)]
    assert "tall_fridge" not in short and "dishwasher" not in short
    assert {"sink", "hob"} <= set(short)


def test_centred_and_symmetric_families():
    tv = layout("tv_unit", 3.0)
    assert tv[0].kind == tv[-1].kind == "tall_shelf"
    media = next(m for m in tv if m.kind == "media")
    left = sum(m.width for m in tv[: tv.index(media)])
    assert left + media.width / 2 == pytest.approx(1.5)  # media unit centred
    seat = layout("window_seat", 2.1)
    assert seat[0].kind in ("drawers", FILLER) and any(m.kind == "seat" for m in seat)
    assert [m.kind for m in layout("vanity", 0.6)].count("basin") == 1


@pytest.mark.parametrize(
    ("family", "length"), [("kitchen", 1.2), ("tv_unit", 0.8), ("vanity", 0.3)]
)
def test_too_short_is_a_clear_error(family, length):
    with pytest.raises(LayoutError, match="needs at least|too short"):
        layout(family, length)


def test_check_rejects_wrong_modules():
    assert "has no" in (check("wardrobe", 2.4, layout("kitchen", 2.4)) or "")
    assert "add up" in (check("wardrobe", 1.0, layout("wardrobe", 1.6)) or "")


# Ops and geometry ---------------------------------------------------------------------------


def _run(
    rid="k1",
    family="kitchen",
    start=0.5,
    length=3.6,
    upper=True,
    wall="e3",
    room="kitchen",
    side="left",
):
    return {"op": "add_builtin", "run": {"id": rid, "family": family, "room_id": room, "wall_id": wall,
            "side": side, "start_m": start, "length_m": length, "modules": [], "upper": upper}}  # fmt: skip


def test_add_builtin_lays_out_and_sits_on_the_wall_face(base):
    r = resolve(
        base, [OP.validate_python(_run(start=4.2, length=2.4))]
    )  # x 5.8..3.4, clear of the window
    run = r.scene.builtins[0]
    assert sum(m.width for m in run.modules) == pytest.approx(2.4)
    b = r.builtins["k1"]
    base_mods = [m for m in b.modules if m.z == 0]
    assert len(base_mods) == len(run.modules)
    wall_face = (
        7 - 0.125
    )  # e3 runs along y = 7, 0.25 thick; the kitchen is above it (y < 7)
    for m in base_mods:
        f = module_footprint(m)
        assert f.bounds[3] == pytest.approx(
            wall_face, abs=1e-6
        )  # back against the face
        assert m.yaw % 360 == pytest.approx(180)  # front towards the room (-y)
    # wall units over the worktop modules, a hood over the hob, none over the tall fridge
    uppers = {m.kind for m in b.modules if m.z > 0}
    assert {"wall_unit", "hood"} <= uppers
    fridge = next(m for m in base_mods if m.kind == "tall_fridge")
    assert not any(m.z > 0 and abs(m.x - fridge.x) < 1e-6 for m in b.modules)
    assert "builtin:k1:front" in r.surfaces and "builtin:k1:top" in r.surfaces


def test_no_wall_units_in_front_of_a_window(base):
    # w_kitchen spans 1.5..3.0 in x along e3, its sill at 0.9 under the units' 1.45
    r = resolve(base, [OP.validate_python(_run(start=3.5, length=4.0))])
    window = Polygon([(1.5, 6), (3.0, 6), (3.0, 7), (1.5, 7)])
    uppers = [module_footprint(m) for m in r.builtins["k1"].modules if m.z > 0]
    assert uppers and not any(u.intersection(window).area > 1e-6 for u in uppers)


def test_builtin_joins_validation_and_follows_its_wall(base):
    # a wardrobe in the living room across the archway's landing, overlapping the sofa
    r = resolve(
        base,
        [
            OP.validate_python(
                _run("w1", "wardrobe", 3.0, 2.0, False, "p3", "living", "right")
            )
        ],
    )
    codes = {w.code for w in r.warnings if "w1" in w.ids}
    assert "object_overlap" in codes
    moved = resolve(base, [OP.validate_python(_run(start=4.6, length=3.6)),
                           OP.validate_python({"op": "update_builtin", "run_id": "k1", "length_m": 2.4})])  # fmt: skip
    assert sum(m.width for m in moved.scene.builtins[0].modules) == pytest.approx(2.4)
    gone = resolve(
        base,
        [
            OP.validate_python(_run()),
            OP.validate_python({"op": "remove_builtin", "run_id": "k1"}),
        ],
    )
    assert gone.builtins == {} and gone.scene.builtins == []


def test_bad_builtin_ops_raise(base):
    with pytest.raises(OpError):
        resolve(base, [OP.validate_python(_run(length=1.0))])  # too short for a kitchen
    with pytest.raises(OpError):
        resolve(base, [OP.validate_python(_run(wall="nope"))])
    off = resolve(base, [OP.validate_python(_run(start=8.0, length=3.6))])
    assert any(w.code == "anchor_off_wall" for w in off.warnings)


# generate_builtin -------------------------------------------------------------------------


def _gen(base, family, region, upper=False):
    return resolve_call(ToolCall("generate_builtin", GenerateBuiltIn(family=family, upper=upper)),
                        resolve(base, []), region, {}, [])  # fmt: skip


def test_generate_builtin_follows_the_drawn_line_and_avoids_doors(base):
    (c,) = _gen(
        base,
        "kitchen",
        Region(kind="line", points=[(0.5, 6.9), (5.5, 6.9)]),
        upper=True,
    )
    r = resolve(base, c.ops)
    run = r.scene.builtins[0]
    assert run.wall_id == "e3" and run.room_id == "kitchen" and run.upper
    assert run.length_m == pytest.approx(5.0, abs=0.02)
    assert not [w for w in r.warnings if run.id in w.ids]
    # bed 2's door is at 1.0..1.9 along p4: a wardrobe along that wall stops short of it
    (c,) = _gen(base, "wardrobe", Region(kind="line", points=[(7.3, 0.2), (7.3, 3.4)]))
    run = c.ops[0].run  # type: ignore[attr-defined]
    door = (1.0, 1.9)
    assert run.start_m >= door[1] or run.start_m + run.length_m <= door[0]


def test_window_seat_goes_under_a_window_a_wardrobe_does_not(base):
    under = Region(kind="box", points=[(1.4, 0.1), (3.6, 0.6)])  # w_living, sill 0.6
    (seat,) = _gen(base, "window_seat", under)
    assert seat.ops[0].run.length_m == pytest.approx(2.2, abs=0.02)  # type: ignore[attr-defined]
    with pytest.raises(ResolveError, match="no free stretch|needs at least|too short"):
        _gen(base, "wardrobe", Region(kind="box", points=[(1.6, 0.1), (3.4, 0.6)]))


# Programs and the solver ------------------------------------------------------------------


def _room_scene(
    outline: list[tuple[float, float]], room_type: str, doors=((0, 0.3, 0.9),)
) -> Scene:
    """A closed room from its corners; doors: (wall index, offset, width)."""
    walls = [{"id": f"w{i}", "a": a, "b": outline[(i + 1) % len(outline)], "thickness": 0.2, "height": 2.6,
              "kind": "exterior"} for i, a in enumerate(outline)]  # fmt: skip
    openings = [{"id": f"d{n}", "wall_id": f"w{i}", "type": "door", "offset": off, "width": w, "height": 2.1,
                 "sill": 0.0, "hinge_side": "left", "opens": "in"} for n, (i, off, w) in enumerate(doors)]  # fmt: skip
    seed = Polygon(outline).representative_point()
    return Scene.model_validate({"walls": walls, "openings": openings, "objects": [],
        "rooms": [{"id": "r", "label": "Room", "type": room_type, "seed": (seed.x, seed.y)}]})  # fmt: skip


RECT = [(0, 0), (5, 0), (5, 4), (0, 4)]
L_SHAPE = [(0, 0), (6, 0), (6, 3), (3, 3), (3, 6), (0, 6)]
NARROW = [(0, 0), (6, 0), (6, 2.2), (0, 2.2)]
TINY = [(0, 0), (1.8, 0), (1.8, 1.6), (0, 1.6)]


def _solve(scene: Scene, program: str, zone=None, region=None, seed=7):
    r = resolve(scene, [])
    room = next(x for x in r.rooms if x.id == "r")
    p: Program = load_programs()[program]
    return r, solve(
        r, room, region or Polygon(), p, p.zone_items(zone), CATALOG, seed=seed
    )


def _hard_ok(scene: Scene, ops) -> list[str]:
    """Warnings the solver must never cause (walkways it reports as given up instead)."""
    r = resolve(scene, ops)
    hard = {
        "door_swing_blocked",
        "object_overlap",
        "object_overlaps_wall",
        "object_outside_room",
        "window_blocked",
    }
    return [f"{w.code}: {w.message}" for w in r.warnings if w.code in hard]


@pytest.mark.parametrize(("outline", "program"), [(RECT, "living"), (L_SHAPE, "living"), (RECT, "bedroom"),
                                                  (L_SHAPE, "dining"), (NARROW, "study"), (RECT, "kitchen")])  # fmt: skip
def test_programs_furnish_rooms_of_several_shapes(outline, program):
    scene = _room_scene(outline, program)
    _, sol = _solve(scene, program)
    required = {i.id for i in load_programs()[program].items if i.required}
    assert required <= {k.split("#")[0] for k in sol.placed}
    assert _hard_ok(scene, sol.ops) == []
    for op in sol.ops:  # inside the room, clear of the door's landing
        assert op.object.anchor.room_id == "r"  # type: ignore[attr-defined]


def test_relations_hold_in_an_open_living_room():
    scene = _room_scene(RECT, "living")
    _, sol = _solve(scene, "living")
    after = resolve(scene, sol.ops)
    pose = {o.category: after.poses[o.id] for o in after.scene.objects}
    assert sol.gave_up == []
    sofa, tv, table = pose["sofa"], pose["tv_stand"], pose["coffee_table"]
    # the TV faces the sofa across the room, the coffee table between them
    assert math.cos(math.radians(sofa.yaw - tv.yaw)) == pytest.approx(-1, abs=1e-6)
    between = min(sofa.x, tv.x) - 0.3 <= table.x <= max(sofa.x, tv.x) + 0.3
    assert between and min(sofa.y, tv.y) - 0.3 <= table.y <= max(sofa.y, tv.y) + 0.3
    walled = [o for o in after.scene.objects if o.category in ("sofa", "tv_stand")]
    assert all(o.anchor.kind == "wall" for o in walled)  # they follow wall edits


def test_solver_is_deterministic():
    scene = _room_scene(L_SHAPE, "living")
    _, a = _solve(scene, "living")
    _, b = _solve(scene, "living")
    assert [o.model_dump() for o in a.ops] == [o.model_dump() for o in b.ops]
    assert a.gave_up == b.gave_up


def test_region_restricts_the_solver():
    scene = _room_scene(L_SHAPE, "living")
    region = Polygon([(0, 3), (3, 3), (3, 6), (0, 6)])
    _, sol = _solve(scene, "living", zone="reading", region=region)
    after = resolve(scene, sol.ops)
    for o in after.scene.objects:
        p = after.poses[o.id]
        assert region.buffer(1e-6).contains(Polygon(_corners(p, o.dims.w, o.dims.d)))
    assert {o.category for o in after.scene.objects} == {"armchair", "floor_lamp"}


def _corners(p, w, d):
    c, s = math.cos(math.radians(p.yaw)), math.sin(math.radians(p.yaw))
    return [(p.x + u * c - v * s, p.y + u * s + v * c) for u, v in ((-w / 2, -d / 2), (w / 2, -d / 2), (w / 2, d / 2), (-w / 2, d / 2))]  # fmt: skip


def test_too_small_gives_a_clear_error_or_gives_up():
    scene = _room_scene(TINY, "bedroom")
    with pytest.raises(SolveError, match="no room for the bed"):
        _solve(scene, "bedroom")
    scene = _room_scene(NARROW, "living")
    _, sol = _solve(scene, "living")
    assert sol.placed and all(isinstance(g, str) and g for g in sol.gave_up)


def test_furnish_zone_tool(base):
    r = resolve(base, [])
    living = from_shape(next(x for x in r.rooms if x.id == "living").polygon)  # type: ignore[arg-type]
    region = Region(kind="lasso", points=list(living.exterior.coords)[:-1])
    (c,) = resolve_call(
        ToolCall("furnish_zone", FurnishZone(purpose="a reading corner")),
        r,
        region,
        CATALOG,
        [],
    )
    assert c.label.startswith("reading zone in Living room")
    after = resolve(base, c.ops)
    added = {o.category for o in after.scene.objects} - {
        o.category for o in base.objects
    }
    assert added == {"armchair", "floor_lamp"}
    with pytest.raises(ResolveError, match="no .* zone"):
        resolve_call(ToolCall("furnish_zone", FurnishZone(purpose="x", program="living", zone="nope")),
                     r, region, CATALOG, [])  # fmt: skip
