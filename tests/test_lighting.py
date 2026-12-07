"""Lights: grid and furniture placement, strips, resolution; and the sun's direction."""

import math
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from shapely import Point, box

from scaenographia.design.variants import OP, resolve
from scaenographia.geometry.walls import from_shape
from scaenographia.prompting.client import ToolCall
from scaenographia.prompting.region import Region
from scaenographia.prompting.resolvers import ResolveError, resolve_call
from scaenographia.prompting.tools import LightGrid, LightsOver, LightStrip, PlaceLight
from scaenographia.scene.models import Scene, Site
from scaenographia.styling.daylight import daylight, solar_position, sun_direction
from scaenographia.styling.light_prompting import grid_points
from scaenographia.styling.lighting import kelvin_to_hex

FIXTURE = Path(__file__).parent / "fixtures" / "simple_apartment.json"
UTC = ZoneInfo("UTC")


@pytest.fixture
def base() -> Scene:
    return Scene.model_validate_json(FIXTURE.read_text())


def _box(x0, y0, x1, y1) -> Region:
    return Region(kind="box", points=[(x0, y0), (x1, y1)])


def _call(base, name, args, region, selected=()):
    return resolve_call(
        ToolCall(name, args), resolve(base, []), region, {}, list(selected)
    )


def _ops(*dicts):
    return [OP.validate_python(d) for d in dicts]


# grid placement


def test_grid_is_centred_with_exact_spacing():
    pts = grid_points(box(0, 0, 3.6, 2.4), 1.2)
    assert sorted({x for x, _ in pts}) == pytest.approx([0.6, 1.8, 3.0])
    assert sorted({y for _, y in pts}) == pytest.approx([0.6, 1.8])
    assert len(pts) == 6


def test_grid_rounds_the_count_and_keeps_the_spacing():
    pts = grid_points(box(0, 0, 4.0, 1.0), 1.2)  # 4 / 1.2 = 3.3 -> 3 across, 1 down
    assert sorted(x for x, _ in pts) == pytest.approx([0.8, 2.0, 3.2])
    assert {y for _, y in pts} == {0.5}
    assert grid_points(box(0, 0, 0.5, 0.5), 2.0) == [
        (0.25, 0.25)
    ]  # always at least one


def test_grid_follows_a_rotated_region():
    square = box(0, 0, 2.4, 2.4)
    from shapely import affinity

    pts = grid_points(affinity.rotate(square, 30, origin=(0, 0)), 1.2)
    assert len(pts) == 4
    d = sorted(math.dist(pts[0], p) for p in pts[1:])
    assert d[:2] == pytest.approx([1.2, 1.2], abs=1e-4)


def test_light_grid_in_a_room_clears_the_walls(base):
    (cand,) = _call(base, "place_light_grid",
                    LightGrid(spacing_m=1.2, colour_temp_k=3000, lumens=600), _box(0, 0, 6, 4))  # fmt: skip
    assert (
        len(cand.ops) == 5 * 3
    )  # 6 x 4 m at 1.2 m: 5 by 3, the outer rows 0.6 m from walls
    r = resolve(base, cand.ops)
    living = from_shape(next(x for x in r.rooms if x.id == "living").polygon).buffer(
        -0.4
    )
    assert len(r.lights) == 15 and not r.warnings
    for light in r.lights.values():
        assert living.contains(Point(light.x, light.y))
        assert light.kind == "downlight" and light.z == pytest.approx(
            2.7
        )  # on the ceiling
        assert light.colour == kelvin_to_hex(3000)


def test_light_grid_skips_points_in_walls_across_rooms(base):
    (cand,) = _call(base, "place_light_grid",
                    LightGrid(spacing_m=1.0, colour_temp_k=3000, lumens=600), _box(5, 3, 7, 5))  # fmt: skip
    rooms = {op.light.anchor.room_id for op in cand.ops}
    assert rooms <= {"living", "kitchen", "hall"} and len(rooms) > 1
    r = resolve(base, cand.ops)
    for light in r.lights.values():
        assert min(abs(light.x - 6.0), abs(light.y - 4.0)) >= 0.4  # clear of s1 and p3


def test_point_region_fills_the_whole_room(base):
    (cand,) = _call(base, "place_light_grid", LightGrid(spacing_m=2.0, colour_temp_k=2700, lumens=500),
                    Region(kind="point", points=[(9, 6)]))  # fmt: skip
    assert {op.light.anchor.room_id for op in cand.ops} == {"bed1"}


# furniture, strips, single lights


def test_two_pendants_over_the_dining_table(base):
    args = LightsOver(
        kind="pendant", count=2, over="dining_table", colour_temp_k=2700, lumens=900
    )
    (cand,) = _call(base, "place_lights_over", args, _box(1, 4.5, 5, 6.5))
    r = resolve(base, cand.ops)
    lights = sorted(r.lights.values(), key=lambda x: x.x)
    assert [(l.x, l.y) for l in lights] == [
        pytest.approx((2.6, 5.5)),
        pytest.approx((3.4, 5.5)),
    ]
    assert all(
        l.z == pytest.approx(0.75 + 0.75) for l in lights
    )  # 0.75 above the 0.75 m table


def test_lights_over_needs_the_object(base):
    with pytest.raises(ResolveError):
        _call(base, "place_lights_over",
              LightsOver(kind="pendant", count=1, over="kitchen_island", colour_temp_k=2700, lumens=900),
              _box(1, 4.5, 5, 6.5))  # fmt: skip


def test_strip_along_a_drawn_line_on_the_wall(base):
    line = Region(
        kind="line", points=[(0.5, 6.8), (4.5, 6.8)]
    )  # along e3, in the kitchen
    (cand,) = _call(base, "place_light_strip",
                    LightStrip(under="wall_cabinet", colour_temp_k=3000, lumens_per_m=500), line)  # fmt: skip
    (op,) = cand.ops
    assert "no wall-mounted wall cabinet" in cand.label
    assert op.light.anchor.wall_id == "e3" and op.light.length_m == pytest.approx(4.0)
    assert op.light.lumens == pytest.approx(2000)
    light = resolve(base, cand.ops).lights[op.light.id]
    assert light.z == pytest.approx(1.45) and light.room_id == "kitchen"
    assert light.x == pytest.approx(2.5) and 6.4 < light.y < 6.9


def test_wall_light_goes_on_the_nearest_wall(base):
    (cand,) = _call(base, "place_light", PlaceLight(kind="wall", colour_temp_k=2700, lumens=400),
                    Region(kind="point", points=[(5.6, 2.0)]))  # fmt: skip
    assert cand.ops[0].light.anchor.wall_id == "s1"


def test_light_ops_update_remove_and_flag(base):
    add = {"op": "add_light", "light": {"id": "l1", "kind": "pendant",
                                        "anchor": {"kind": "room", "room_id": "living", "u": 0.5, "v": 0.5}}}  # fmt: skip
    r = resolve(base, _ops(add))
    assert r.lights["l1"].z == pytest.approx(2.7 - 0.8)
    r = resolve(
        base,
        _ops(
            add,
            {"op": "update_light", "light_id": "l1", "height_m": 3.5, "lumens": 1200},
        ),
    )
    assert r.lights["l1"].z == pytest.approx(2.7) and r.lights["l1"].lumens == 1200
    assert [w.code for w in r.warnings] == ["light_above_ceiling"]
    r = resolve(base, _ops(add, {"op": "remove_light", "light_id": "l1"}))
    assert r.lights == {} and r.scene.lights == []


def test_kelvin_colours():
    warm, cool = kelvin_to_hex(2700), kelvin_to_hex(6500)
    r, g, b = (int(warm[i : i + 2], 16) for i in (1, 3, 5))
    assert r == 255 and r > g > b
    assert all(int(cool[i : i + 2], 16) > 245 for i in (1, 3, 5))


# the sun


GREENWICH = Site(latitude=51.4769, longitude=0.0, timezone="UTC")


def test_equinox_noon_sun_is_due_south_at_the_colatitude():
    az, el = solar_position(GREENWICH, datetime(2024, 3, 20, 12, 7, tzinfo=UTC))
    assert az == pytest.approx(180, abs=1)
    assert el == pytest.approx(90 - 51.4769, abs=0.5)


def test_solstice_sun_overhead_on_the_tropic():
    tropic = Site(latitude=23.44, longitude=0.0)
    _, el = solar_position(tropic, datetime(2024, 6, 20, 12, 2, tzinfo=UTC))
    assert el == pytest.approx(90, abs=0.7)
    _, night = solar_position(GREENWICH, datetime(2024, 6, 21, 0, 0, tzinfo=UTC))
    assert night < 0


def test_southern_hemisphere_noon_sun_is_north():
    az, _ = solar_position(Site(latitude=-33.87, longitude=151.21, timezone="Australia/Sydney"),
                           datetime(2024, 1, 15, 13, 0, tzinfo=ZoneInfo("Australia/Sydney")))  # fmt: skip
    assert az < 30 or az > 330


@pytest.mark.parametrize(
    ("north_deg", "azimuth", "want"),
    [
        (0, 180, (0, 1)),  # north is plan up (-y): the southern sun is down the page
        (0, 90, (1, 0)),  # east is right
        (90, 180, (-1, 0)),  # north turned to the right: south is left
        (180, 0, (0, 1)),  # north points down the page
    ],
)
def test_sun_direction_follows_north(north_deg, azimuth, want):
    x, y, z = sun_direction(azimuth, 30, north_deg)
    h = math.cos(math.radians(30))
    assert (x, y) == pytest.approx((want[0] * h, want[1] * h), abs=1e-6)
    assert z == pytest.approx(0.5)
    assert math.hypot(x, y, z) == pytest.approx(1)


def test_daylight_presets():
    d = daylight(GREENWICH, date(2024, 6, 21), 0)
    p = d.presets
    assert p["evening"] is None
    assert p["morning"] == 9 * 60
    assert 11 * 60 + 50 <= p["midday"] <= 12 * 60 + 10  # solar noon at Greenwich, UTC
    golden = next(s for s in d.path if s.minute == p["golden_hour"])
    assert 0 < golden.elevation <= 6 and p["golden_hour"] > p["midday"]
    polar_night = daylight(
        Site(latitude=80, longitude=0), date(2024, 12, 21), 0
    ).presets
    assert polar_night == {
        "morning": None,
        "midday": None,
        "golden_hour": None,
        "evening": None,
    }
