import json
from pathlib import Path

import ezdxf
import pytest
from pydantic import ValidationError

from scaenographia.ichnographia.dxf import scene_to_dxf
from scaenographia.scene import Project, Scene

FIXTURE = Path(__file__).parent / "fixtures" / "simple_apartment.json"


@pytest.fixture
def data() -> dict:
    return json.loads(FIXTURE.read_text())


def test_fixture_loads(data):
    scene = Scene.model_validate(data)
    assert (len(scene.rooms), len(scene.walls)) == (2, 7)
    assert sorted(o.type for o in scene.openings) == [
        "door",
        "door",
        "window",
        "window",
    ]


def test_json_round_trip(data):
    scene = Scene.model_validate(data)
    again = Scene.model_validate_json(scene.model_dump_json())
    assert again == scene
    assert json.loads(scene.model_dump_json()) == data
    project = Project(id="p1", name="demo", scene=scene)
    assert Project.model_validate_json(project.model_dump_json()) == project


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda d: d["walls"][0].update(b=d["walls"][0]["a"]), "zero length"),
        (lambda d: d["openings"][2].update(offset=4.0), "exceeds wall w1 length"),
        (lambda d: d["openings"][0].update(offset=-0.1), "greater than or equal to 0"),
        (lambda d: d["openings"][2].update(sill=2.0), "exceeds wall w1 height"),
        (lambda d: d["openings"][0].update(wall_id="nope"), "unknown wall"),
        (
            lambda d: d["rooms"][0].update(polygon=[[0, 0], [5, 4], [5, 0], [0, 4]]),
            "valid simple polygon",
        ),
        (
            lambda d: d["rooms"][0].update(polygon=[[0, 0], [1, 1], [2, 2]]),
            "valid simple polygon",
        ),
        (lambda d: d["walls"][1].update(id="w1"), "duplicate ids"),
        (lambda d: d["walls"][0].update(thickness=0), "greater than 0"),
        (lambda d: d["objects"][0].update(room_id="attic"), "unknown room"),
        (lambda d: d["objects"][0].update(source="lidar"), "plan"),
        (lambda d: d["capture"]["T_video_to_plan"][3].__setitem__(0, 1.0), "last row"),
        (lambda d: d["capture"]["frame_index"].pop(), "one entry per trajectory point"),
        (lambda d: d.update(units="ft"), "'m'"),
        (lambda d: d.update(extra_field=1), "Extra inputs"),
    ],
)
def test_validation_rejects(data, mutate, message):
    mutate(data)
    with pytest.raises(ValidationError, match=message):
        Scene.model_validate(data)


def test_opening_flush_with_wall_end_is_valid(data):
    data["openings"][2].update(offset=3.5, width=1.5)  # ends exactly at w1's 5 m end
    Scene.model_validate(data)


def test_dxf_export(data, tmp_path):
    path = tmp_path / "plan.dxf"
    scene_to_dxf(Scene.model_validate(data), path)

    doc = ezdxf.readfile(path)
    assert doc.units == ezdxf.units.M
    msp = doc.modelspace()
    counts = {
        layer: len(msp.query(f'LWPOLYLINE[layer=="{layer}"]'))
        for layer in ("WALLS", "DOORS", "WINDOWS", "ROOMS")
    }
    assert counts == {"WALLS": 7, "DOORS": 2, "WINDOWS": 2, "ROOMS": 2}
    assert sorted(t.dxf.text for t in msp.query("TEXT")) == ["Bedroom", "Living room"]

    # w1 runs (0,0)->(5,0), 0.2 thick: footprint spans x 0..5, y -0.1..0.1, in metres.
    w1 = msp.query('LWPOLYLINE[layer=="WALLS"]').first
    xs, ys = zip(*((x, y) for x, y, *_ in w1.get_points()))
    assert (min(xs), max(xs), min(ys), max(ys)) == pytest.approx((0, 5, -0.1, 0.1))
