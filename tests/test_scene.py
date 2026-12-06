import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from scaenographia.scene import Project, Scene

FIXTURE = Path(__file__).parent / "fixtures" / "simple_apartment.json"


@pytest.fixture
def data() -> dict:
    return json.loads(FIXTURE.read_text())


def test_fixture_loads(data):
    scene = Scene.model_validate(data)
    assert (len(scene.walls), len(scene.openings), len(scene.rooms)) == (9, 11, 6)
    assert sum(r.type == "bedroom" for r in scene.rooms) == 2


def test_json_round_trip(data):
    scene = Scene.model_validate(data)
    assert Scene.model_validate_json(scene.model_dump_json()) == scene
    assert json.loads(scene.model_dump_json()) == json.loads(json.dumps(data))
    project = Project(id="p1", name="demo", scene=scene)
    assert Project.model_validate_json(project.model_dump_json()) == project


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda d: d["walls"][0].update(b=d["walls"][0]["a"]), "zero length"),
        (lambda d: d["walls"][0].update(kind="curtain"), "exterior"),
        (lambda d: d["openings"][0].update(wall_id="nope"), "unknown wall"),
        (lambda d: d["openings"][0].update(type="hatch"), "door"),
        (lambda d: d["rooms"][0].update(type="garage"), "living"),
        (lambda d: d["walls"][1].update(id="e1"), "duplicate ids"),
        (lambda d: d["objects"][0]["anchor"].update(kind="ceiling"), "wall"),
        (lambda d: d["objects"][0].update(source="lidar"), "plan"),
        (lambda d: d["objects"][0]["dims"].update(w=0), "greater than 0"),
        (lambda d: d.update(units="ft"), "'m'"),
        (lambda d: d.update(extra_field=1), "Extra inputs"),
    ],
)
def test_validation_rejects(data, mutate, message):
    mutate(data)
    with pytest.raises(ValidationError, match=message):
        Scene.model_validate(data)
