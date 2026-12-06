import json
from pathlib import Path
from types import SimpleNamespace

import httpx2
import numpy as np
import pytest
from pydantic import ValidationError
from shapely.geometry import Polygon

from scaenographia.placement import client as llm
from scaenographia.placement.solver import (
    PlacementError,
    apply_call,
    apply_calls,
    footprint,
    front,
    load_catalog,
)
from scaenographia.placement.tools import (
    AddObject,
    DeleteObject,
    MoveObject,
    RotateObject,
    build_tools,
    parse_call,
)
from scaenographia.scene.legacy import Scene
from scaenographia.worker import models as mm

FIXTURE = Path(__file__).parent / "fixtures" / "legacy_apartment.json"
CATALOG = load_catalog()
LIVING = Polygon([(0, 0), (5, 0), (5, 4), (0, 4)])
INSET = 0.1 + 0.02  # half the thickest wall (0.2 m) + gap


@pytest.fixture
def empty() -> Scene:
    """The fixture apartment without furniture."""
    return Scene.model_validate({**json.loads(FIXTURE.read_text()), "objects": []})


def add(category, room_id, relation, target=None):
    return AddObject(
        category=category, room_id=room_id, relation=relation, target=target, style=None
    )


def fp(o):
    return footprint(o.pos[0], o.pos[1], o.yaw_deg, o.bbox[0], o.bbox[1])


def assert_valid_layout(scene: Scene):
    rooms = {r.id: Polygon(r.polygon).buffer(-INSET + 1e-6) for r in scene.rooms}
    for o in scene.objects:
        assert rooms[o.room_id].covers(fp(o)), f"{o.id} leaves its room"
    for i, a in enumerate(scene.objects):
        for b in scene.objects[i + 1 :]:
            assert fp(a).intersection(fp(b)).area < 1e-6, f"{a.id} overlaps {b.id}"


# --- solver ----------------------------------------------------------------------------------


def test_against_north_wall_backs_onto_it_and_faces_into_the_room(empty):
    scene, note = apply_call(empty, add("sofa", "living", "against_wall", "n"), CATALOG)
    sofa = scene.objects[-1]
    assert (
        sofa.id == "sofa-1"
        and sofa.source == "prompt"
        and sofa.asset == "assets/models/sofa.glb"
    )
    assert front(sofa.yaw_deg) == pytest.approx((0, 1))  # faces south, into the room
    assert min(y for _, y in fp(sofa).exterior.coords) == pytest.approx(
        INSET
    )  # back flush with the wall
    assert sofa.pos[0] == pytest.approx(2.5)  # centred on the wall
    assert note == "added sofa-1 (against wall n)"
    assert_valid_layout(scene)


@pytest.mark.parametrize(
    ("wall", "facing"), [("s", (0, -1)), ("e", (-1, 0)), ("w", (1, 0))]
)
def test_every_wall_direction_faces_inwards(empty, wall, facing):
    scene, _ = apply_call(
        empty, add("bookshelf", "bedroom", "against_wall", wall), CATALOG
    )
    assert front(scene.objects[-1].yaw_deg) == pytest.approx(facing, abs=1e-9)
    assert_valid_layout(scene)


def test_second_object_on_the_same_wall_slides_along_it(empty):
    calls = [
        add("armchair", "living", "against_wall", "n"),
        add("armchair", "living", "against_wall", "n"),
    ]
    scene, _notes = apply_calls(empty, calls, CATALOG)
    a, b = scene.objects
    assert (a.id, b.id) == ("armchair-1", "armchair-2")
    assert abs(a.pos[0] - b.pos[0]) >= 0.85 - 1e-9  # side by side, not stacked
    assert a.pos[1] == pytest.approx(b.pos[1])
    assert_valid_layout(scene)


def test_first_object_is_centred_so_a_second_long_one_may_not_fit(empty):
    # 4.76 m of usable wall, first sofa centred: 1.38 m left either side, too little for 2 m.
    calls = [add("sofa", "living", "against_wall", "n")] * 2
    with pytest.raises(
        PlacementError,
        match="sofa .* against the north wall of Living room: it would overlap sofa-1",
    ):
        apply_calls(empty, calls, CATALOG)


def test_door_zone_is_kept_clear(empty):
    # Entrance d1 is on the living room's west wall (x=0) from y=1.6 to y=2.5. An armchair
    # centred on that wall (y=2) would stand in the doorway, so it slides clear of it.
    scene, _ = apply_call(
        empty, add("armchair", "living", "against_wall", "w"), CATALOG
    )
    ys = [y for _, y in fp(scene.objects[-1]).exterior.coords]
    assert max(ys) <= 1.6 + 1e-6 or min(ys) >= 2.5 - 1e-6
    # A 2 m sofa fits neither 1.48 m nor 1.38 m of wall beside the door.
    with pytest.raises(
        PlacementError,
        match="against the west wall of Living room: it would block a door",
    ):
        apply_call(empty, add("sofa", "living", "against_wall", "w"), CATALOG)


def test_object_that_does_not_fit_gives_a_clear_error(empty):
    full = [
        add("wardrobe", "bedroom", "against_wall", "n")
    ] * 2  # bedroom's north wall is ~2.8 m usable
    with pytest.raises(
        PlacementError,
        match=r"wardrobe \(1.20 x 0.60 m\) does not fit against the north wall of Bedroom: it would overlap wardrobe-1",
    ):
        apply_calls(empty, full, CATALOG)
    with pytest.raises(PlacementError, match="that wall is"):
        apply_call(
            empty,
            add("bed_double", "bedroom", "against_wall", "n"),
            CATALOG.copy()
            | {
                "bed_double": CATALOG["bed_double"].model_copy(
                    update={"size": (3.5, 2.0, 0.5)}
                )
            },
        )


def test_apply_calls_is_all_or_nothing(empty):
    calls = [
        add("sofa", "living", "against_wall", "n"),
        add("bed_double", "bedroom", "center"),
        add("bed_double", "bedroom", "center"),  # 2 x 2.0 m deep: no room in 4 m
    ]
    with pytest.raises(PlacementError, match="overlap bed_double-1"):
        apply_calls(empty, calls, CATALOG)
    assert empty.objects == []  # input scene untouched


def test_a_second_centre_piece_slides_along_the_room(empty):
    scene, _ = apply_calls(empty, [add("wardrobe", "bedroom", "center")] * 2, CATALOG)
    (x1, y1), (x2, y2) = [o.pos[:2] for o in scene.objects]
    assert (x1, y1) == pytest.approx((6.5, 2.0))  # the bedroom's centre
    assert (
        x2 == pytest.approx(x1) and abs(y2 - y1) >= 0.6
    )  # moved along y, the long axis


def test_corner_center_facing_next_to(empty):
    scene, _ = apply_calls(
        empty,
        [
            add("tv_stand", "living", "against_wall", "n"),
            add("sofa", "living", "facing", "tv_stand-1"),
            add("floor_lamp", "living", "next_to", "sofa-1"),
            add("plant", "living", "corner", "se"),
            add("coffee_table", "living", "center"),
        ],
        CATALOG,
    )
    tv, sofa, lamp, plant, table = scene.objects
    assert front(sofa.yaw_deg) == pytest.approx(
        (0, -1), abs=1e-9
    )  # turned back towards the TV
    # 2.5 m away would push the sofa through the south wall, so the next distance (2.0 m) is used.
    assert sofa.pos[0] == pytest.approx(tv.pos[0]) and sofa.pos[1] - tv.pos[
        1
    ] == pytest.approx(0.225 + 2.0 + 0.45)
    assert lamp.yaw_deg == sofa.yaw_deg and abs(
        lamp.pos[0] - sofa.pos[0]
    ) == pytest.approx(1.0 + 0.05 + 0.2)
    sx, sy = max(fp(plant).exterior.coords, key=lambda p: p[0] + p[1])
    assert (sx, sy) == pytest.approx(
        (5 - INSET, 4 - INSET)
    )  # tucked into the south-east corner
    assert table.pos[:2] == pytest.approx((2.5, 2.0))
    assert_valid_layout(scene)


def test_target_by_category_refers_to_the_newest_object_of_it(empty):
    # The LLM cannot know "desk-1" before it exists, so it names the category within one request.
    calls = [
        add("desk", "bedroom", "against_wall", "s"),
        add("office_chair", "bedroom", "facing", "desk"),
    ]
    scene, _ = apply_calls(empty, calls, CATALOG)
    desk, chair = scene.objects
    assert front(chair.yaw_deg) == pytest.approx(
        (0, 1), abs=1e-9
    )  # desk faces north, chair faces it (south)
    assert chair.pos[0] == pytest.approx(desk.pos[0]) and chair.pos[1] < desk.pos[1]
    with pytest.raises(PlacementError, match="no object or category 'sofa'"):
        apply_call(empty, add("armchair", "living", "next_to", "sofa"), CATALOG)


def test_move_rotate_delete(empty):
    scene, _ = apply_calls(empty, [add("desk", "living", "against_wall", "n")], CATALOG)
    scene, _ = apply_call(
        scene,
        MoveObject(
            object_id="desk-1", room_id="bedroom", relation="against_wall", target="e"
        ),
        CATALOG,
    )
    desk = scene.objects[0]
    assert desk.room_id == "bedroom" and front(desk.yaw_deg) == pytest.approx(
        (-1, 0), abs=1e-9
    )
    scene, _ = apply_call(
        scene, RotateObject(object_id="desk-1", delta_deg=180), CATALOG
    )
    assert scene.objects[0].yaw_deg == pytest.approx((desk.yaw_deg + 180) % 360)
    scene, note = apply_call(scene, DeleteObject(object_id="desk-1"), CATALOG)
    assert scene.objects == [] and note == "deleted desk-1"


def test_rotation_into_a_wall_is_refused(empty):
    scene, _ = apply_call(empty, add("sofa", "bedroom", "against_wall", "n"), CATALOG)
    with pytest.raises(
        PlacementError,
        match="cannot rotate sofa-1 by 90 degrees: it would cross the room's walls",
    ):
        apply_call(scene, RotateObject(object_id="sofa-1", delta_deg=90), CATALOG)


# --- tool schemas and call validation ----------------------------------------------------------


def test_tools_are_openai_strict_with_scene_enums(empty):
    scene, _ = apply_call(empty, add("sofa", "living", "center"), CATALOG)
    tools = {
        t["function"]["name"]: t["function"]
        for t in build_tools(scene, sorted(CATALOG))
    }
    assert set(tools) == {"add_object", "move_object", "rotate_object", "delete_object"}
    for f in tools.values():
        params = f["parameters"]
        assert f["strict"] is True and params["additionalProperties"] is False
        assert params["required"] == list(params["properties"])  # every field required
    add_params = tools["add_object"]["parameters"]["properties"]
    assert add_params["room_id"]["enum"] == ["living", "bedroom"]
    assert add_params["category"]["enum"] == sorted(CATALOG)
    assert add_params["style"]["type"] == ["string", "null"]  # optional -> nullable
    assert (
        None in add_params["target"]["enum"]
        and "sofa-1" in add_params["target"]["enum"]
    )
    assert (
        "desk" in add_params["target"]["enum"]
    )  # categories too, for objects added in the same request
    assert tools["delete_object"]["parameters"]["properties"]["object_id"]["enum"] == [
        "sofa-1"
    ]
    assert {t["function"]["name"] for t in build_tools(empty, ["sofa"])} == {
        "add_object"
    }  # no objects yet


@pytest.mark.parametrize(
    "args",
    [
        {
            "category": "sofa",
            "room_id": "living",
            "relation": "against_wall",
            "target": "up",
            "style": None,
        },
        {
            "category": "sofa",
            "room_id": "living",
            "relation": "corner",
            "target": "n",
            "style": None,
        },
        {
            "category": "sofa",
            "room_id": "living",
            "relation": "facing",
            "target": None,
            "style": None,
        },
        {
            "category": "sofa",
            "room_id": "living",
            "relation": "center",
            "target": "n",
            "style": None,
        },
        {
            "category": "sofa",
            "room_id": "living",
            "relation": "center",
            "target": None,
        },  # style missing
        {
            "category": "sofa",
            "room_id": "living",
            "relation": "center",
            "target": None,
            "style": None,
            "x": 1,
        },
    ],
)
def test_parse_call_rejects_malformed_arguments(args):
    with pytest.raises(ValidationError):
        parse_call("add_object", json.dumps(args))


# --- LLM client (mocked) -----------------------------------------------------------------------


def _response(*calls):
    tool_calls = [
        SimpleNamespace(id=f"c{i}", function=SimpleNamespace(name=name, arguments=args))
        for i, (name, args) in enumerate(calls)
    ]
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=None, tool_calls=tool_calls or None)
            )
        ]
    )


class FakeLLM:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.requests.append(kwargs)
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


GOOD = json.dumps(
    {
        "category": "sofa",
        "room_id": "living",
        "relation": "against_wall",
        "target": "n",
        "style": None,
    }
)


def test_client_forces_tool_use_and_describes_the_scene(empty):
    fake = FakeLLM(_response(("add_object", GOOD)))
    calls = llm.plan_edits(
        "put a sofa against the north wall", empty, CATALOG, client=fake
    )
    assert calls == [add("sofa", "living", "against_wall", "n")]
    req = fake.requests[0]
    assert req["tool_choice"] == "required"
    assert req["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    system = req["messages"][0]["content"]
    assert (
        "living (Living room)" in system
        and "bedroom (Bedroom)" in system
        and "Objects: none yet" in system
    )


def test_client_retries_once_with_the_validation_error(empty):
    bad = json.dumps(
        {
            "category": "sofa",
            "room_id": "living",
            "relation": "corner",
            "target": "n",
            "style": None,
        }
    )
    fake = FakeLLM(_response(("add_object", bad)), _response(("add_object", GOOD)))
    assert len(llm.plan_edits("sofa", empty, CATALOG, client=fake)) == 1
    retry_messages = fake.requests[1]["messages"]
    assert (
        retry_messages[-1]["role"] == "user"
        and "invalid" in retry_messages[-1]["content"]
    )
    assert (
        retry_messages[-3]["role"] == "assistant"
        and retry_messages[-2]["role"] == "tool"
    )


def test_client_gives_up_after_two_bad_responses_or_no_server(empty):
    with pytest.raises(llm.LLMError, match="invalid tool calls twice"):
        llm.plan_edits(
            "sofa",
            empty,
            CATALOG,
            client=FakeLLM(_response(), _response(("add_object", "{not json"))),
        )
    with pytest.raises(llm.LLMError, match="request failed"):
        llm.plan_edits(
            "sofa", empty, CATALOG, client=FakeLLM(ConnectionError("refused"))
        )


# --- vLLM sleep / wake around heavy stages ------------------------------------------------------


@pytest.fixture
def llm_calls(monkeypatch):
    """Record POSTs to the vLLM server; behaviour is set per test via `.mode`."""
    calls = SimpleNamespace(paths=[], mode="up")

    def post(url, timeout):
        calls.paths.append(url)
        if calls.mode == "down":
            raise httpx2.ConnectError("connection refused")
        return httpx2.Response(200, request=httpx2.Request("POST", url))

    monkeypatch.setattr(mm.httpx2, "post", post)
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:8000/v1")
    return calls


def test_heavy_stage_sleeps_llm_and_wakes_it_even_on_failure(llm_calls):
    order = []
    with mm.ModelManager().stage("reconstruct", heavy=True):
        order.append(list(llm_calls.paths))
    assert order == [
        ["http://127.0.0.1:8000/sleep?level=1"]
    ]  # asleep while the stage ran
    assert llm_calls.paths[-1] == "http://127.0.0.1:8000/wake_up"

    llm_calls.paths.clear()
    with pytest.raises(RuntimeError), mm.ModelManager().stage("layout", heavy=True):
        raise RuntimeError("stage crashed")
    assert llm_calls.paths == [
        "http://127.0.0.1:8000/sleep?level=1",
        "http://127.0.0.1:8000/wake_up",
    ]


def test_light_stage_and_missing_server_do_not_touch_the_llm(llm_calls):
    with mm.ModelManager().stage("extract_frames"):
        pass
    assert llm_calls.paths == []

    llm_calls.mode = "down"
    ran = False
    with mm.ModelManager().stage("reconstruct", heavy=True):
        ran = True
    assert ran and llm_calls.paths == [
        "http://127.0.0.1:8000/sleep?level=1"
    ]  # no wake_up for a server that is not there


def test_stage_registry_marks_heavy_stages():
    from scaenographia.worker.stages import HEAVY_STAGES

    assert {
        "reconstruct",
        "layout",
    } <= HEAVY_STAGES and "extract_frames" not in HEAVY_STAGES


# --- API -------------------------------------------------------------------------------------


def test_prompt_endpoint(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    from scaenographia.api import main

    monkeypatch.setenv("SCAENOGRAPHIA_DATA", str(tmp_path))
    client = TestClient(main.app)
    pid = client.post("/projects", json={"name": "p"}).json()["id"]
    scene = json.loads(FIXTURE.read_text()) | {"objects": []}

    monkeypatch.setattr(
        main,
        "plan_edits",
        lambda prompt, s, catalog: [add("sofa", "living", "against_wall", "n")],
    )
    r = client.post(
        f"/projects/{pid}/prompt", json={"prompt": "a sofa please", "scene": scene}
    )
    assert r.status_code == 200, r.text
    assert r.json()["applied"] == ["added sofa-1 (against wall n)"]
    assert [
        o["id"] for o in client.get(f"/projects/{pid}/scene").json()["objects"]
    ] == ["sofa-1"]  # saved

    monkeypatch.setattr(
        main, "plan_edits", lambda *a: [add("bed_double", "bedroom", "center")] * 2
    )
    r = client.post(f"/projects/{pid}/prompt", json={"prompt": "two beds"})
    assert r.status_code == 422 and "overlap bed_double-1" in r.json()["detail"]
    assert [
        o["id"] for o in client.get(f"/projects/{pid}/scene").json()["objects"]
    ] == ["sofa-1"]  # unchanged

    def down(*a):
        raise llm.LLMError("local LLM request failed: refused")

    monkeypatch.setattr(main, "plan_edits", down)
    assert (
        client.post(f"/projects/{pid}/prompt", json={"prompt": "x"}).status_code == 503
    )
    assert (
        client.post(f"/projects/{pid}/prompt", json={"prompt": ""}).status_code == 422
    )


def test_every_catalogue_item_has_its_model():
    root = Path(__file__).resolve().parents[1]
    missing = [
        k for k, item in load_catalog().items() if not (root / item.glb).is_file()
    ]
    assert not missing, f"no GLB for {missing}: run scripts/build_assets.py"


def test_chairs_around_a_table_face_it_on_both_long_sides(empty):
    scene, _ = apply_calls(
        empty,
        [add("dining_table", "living", "center")]
        + [add("dining_chair", "living", "around", "dining_table")] * 6,
        CATALOG,
    )
    table, *chairs = scene.objects
    t, f = np.array(table.pos[:2]), np.array(front(table.yaw_deg))
    for c in chairs:
        to_table = t - c.pos[:2]
        facing = np.array(front(c.yaw_deg))
        assert np.dot(facing, to_table) > 0  # towards the table, square to its edge
        assert (
            abs(np.dot(facing, f)) == pytest.approx(1) or abs(np.dot(facing, f)) < 1e-9
        )
    offsets = [np.dot(np.array(c.pos[:2]) - t, f) for c in chairs]
    assert sorted(np.sign(offsets[:4])) == [-1, -1, 1, 1]  # two on each long side
    assert all(abs(o) < 0.01 for o in offsets[4:])  # then one at each end


def test_a_coffee_table_sits_close_to_the_sofa_it_faces(empty):
    scene, _ = apply_calls(
        empty,
        [
            add("tv_stand", "living", "against_wall", "n"),
            add("sofa", "living", "facing", "tv_stand"),
            add("coffee_table", "living", "facing", "sofa"),
        ],
        CATALOG,
    )
    tv, sofa, table = scene.objects
    gap = lambda a, b: (
        np.dot(np.subtract(b.pos[:2], a.pos[:2]), front(a.yaw_deg))
        - (a.bbox[1] + b.bbox[1]) / 2
    )
    assert gap(tv, sofa) >= 1.5  # a sofa keeps its viewing distance
    assert gap(sofa, table) == pytest.approx(0.45)  # the table's facing_distance
    assert front(table.yaw_deg) == pytest.approx(
        np.multiply(-1, front(sofa.yaw_deg)), abs=1e-9
    )
