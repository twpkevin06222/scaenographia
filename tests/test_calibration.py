"""Plan calibration on synthetic surveys: the plan's house with known differences, seen as wall
faces in a survey frame related to the plan by a known similarity, plus noise."""

import json
import math

import numpy as np
import pytest

from scaenographia import variant_store
from scaenographia.design.ops import AddOpening, OpError, RenameRoom, SetWallHeight
from scaenographia.design.variants import replay, resolve
from scaenographia.reconstruction import calibrate as cal
from scaenographia.reconstruction.register import apply
from scaenographia.scene import Opening, Room, Scene, Wall

TRUE = (
    0.92,
    0.35,
    np.array([3.0, -2.0]),
)  # survey -> plan: scale, yaw (not a right angle), shift
NOISE = 0.01  # metres, on every survey wall end


def _wall(wid, a, b, kind="partition") -> Wall:
    return Wall(id=wid, a=a, b=b, thickness=0.2, height=2.7, kind=kind)


def plan() -> Scene:
    """10 x 6 m, a full partition at x = 4 and a stub at x = 7 drawn 3.0 m long; a front door
    and a window."""
    return Scene(
        walls=[
            _wall("top", (0, 0), (10, 0), "exterior"), _wall("right", (10, 0), (10, 6), "exterior"),
            _wall("bottom", (0, 6), (10, 6), "exterior"), _wall("left", (0, 0), (0, 6), "exterior"),
            _wall("part", (4, 0), (4, 6)), _wall("stub", (7, 0), (7, 3)),
        ],
        openings=[
            Opening(id="front", wall_id="bottom", type="door", offset=1.0, width=0.9, height=2.1),
            Opening(id="win", wall_id="top", type="window", offset=5.0, width=1.2, height=1.2, sill=0.9),
        ],
        rooms=[Room(id="r1", label="Study", seed=(2, 3)), Room(id="r2", label="Living", seed=(7, 4.5))],
    )  # fmt: skip


# The built house, as interior wall faces in plan metres: the stub is really 2.8 m, the window
# sits 20 cm further along at sill 0.85, the study's ceiling is 2.60 m.
FACES = [
    ((0.1, 0.1), (3.9, 0.1)), ((4.1, 0.1), (6.9, 0.1)), ((7.1, 0.1), (9.9, 0.1)),
    ((0.1, 5.9), (3.9, 5.9)), ((4.1, 5.9), (9.9, 5.9)),
    ((0.1, 0.1), (0.1, 5.9)), ((9.9, 0.1), (9.9, 5.9)),
    ((3.9, 0.1), (3.9, 5.9)), ((4.1, 0.1), (4.1, 5.9)),
    ((6.9, 0.1), (6.9, 2.8)), ((7.1, 0.1), (7.1, 2.8)),
]  # fmt: skip


def survey(params=TRUE, faces=FACES, seed=0, openings=True) -> tuple[dict, np.ndarray]:
    """(layout dict in the survey frame, point cloud in the survey frame)."""
    rng = np.random.default_rng(seed)
    s = params[0]

    def to(p) -> list[float]:
        return cal.to_survey(params, np.array([p]))[0].tolist()

    walls = []
    for i, (a, b) in enumerate(faces):
        qa, qb = (np.array(to(p)) + rng.normal(0, NOISE / s, 2) for p in (a, b))
        walls.append(
            {
                "id": i,
                "a": [*qa, 0.0],
                "b": [*qb, 0.0],
                "height": 2.7 / s,
                "thickness": 0.0,
            }
        )
    layout = {"walls": walls, "doors": [], "windows": [], "boxes": []}
    if openings:  # centre (plan xy), centre height, width, height, on survey wall i
        layout["windows"].append({"id": 0, "wall_id": 1, "center": [*to((5.8, 0.1)), 1.45 / s],
                                  "width": 1.2 / s, "height": 1.2 / s})  # fmt: skip
        layout["doors"].append({"id": 1, "wall_id": 3, "center": [*to((1.45, 5.9)), 1.05 / s],
                                "width": 0.9 / s, "height": 2.1 / s})  # fmt: skip
    cloud = []
    for (x0, x1), ceiling in (((0.3, 3.7), 2.60), ((4.3, 9.7), 2.70)):
        for z, n in ((0.0, 3000), (ceiling, 1500)):
            xy = np.c_[rng.uniform(x0, x1, n), rng.uniform(0.3, 5.7, n)]
            cloud.append(
                np.c_[cal.to_survey(params, xy), (z + rng.normal(0, 0.005, n)) / s]
            )
    return layout, np.concatenate(cloud)


def by_id(c: cal.Calibration) -> dict[str, cal.Measurement]:
    return {m.id: m for m in c.measurements}


def test_registration_recovers_the_known_transform():
    layout, cloud = survey()
    c, _ = cal.calibrate(plan(), 1, layout, "video", cloud)
    f = c.fit
    assert f.reliable and f.method == "search"
    assert f.scale == pytest.approx(TRUE[0], rel=0.005)
    assert math.radians(f.yaw_deg) % (2 * math.pi) == pytest.approx(
        TRUE[1], abs=math.radians(0.3)
    )
    corners = np.array([[0, 0], [10, 0], [10, 6], [0, 6]], float)
    q = cal.to_survey(TRUE, corners)
    err = np.linalg.norm(
        apply((f.scale, math.radians(f.yaw_deg), np.array(f.translation)), q) - corners,
        axis=1,
    )
    assert err.max() < 0.03  # metres, at the plan's corners


def test_measurements_find_the_differences_and_nothing_else():
    layout, cloud = survey()
    c, plan_cloud = cal.calibrate(plan(), 1, layout, "video", cloud)
    m = by_id(c)
    expected = {  # id: (plan, built)
        "wall_length:stub": (3.0, 2.8), "opening_offset:win": (5.0, 5.2), "sill_height:win": (0.9, 0.85),
        "head_height:win": (2.1, 2.05), "ceiling_height:r1": (2.7, 2.6),
    }  # fmt: skip
    for mid, (drawn, built) in expected.items():
        assert m[mid].plan == pytest.approx(drawn) and m[mid].measured == pytest.approx(
            built, abs=0.025
        ), mid
        assert m[mid].differs and m[mid].confidence > 0.5, mid
    for mid in ("wall_length:top", "wall_length:part", "wall_length:left", "opening_width:win",
                "opening_offset:front", "head_height:front", "ceiling_height:r2"):  # fmt: skip
        assert (
            m[mid].measured == pytest.approx(m[mid].plan, abs=0.025)
            and not m[mid].differs
        ), mid
    assert {x.id for x in c.measurements if x.differs} == set(expected)
    assert plan_cloud is not None and plan_cloud[:, 2].max() == pytest.approx(
        2.7, abs=0.03
    )


def test_partly_seen_walls_are_not_measured():
    faces = [f for f in FACES if f != ((4.1, 5.9), (9.9, 5.9))] + [
        ((4.1, 5.9), (6.0, 5.9))
    ]
    layout, cloud = survey(faces=faces)
    c, _ = cal.calibrate(plan(), 1, layout, "video", cloud)
    assert "wall_length:bottom" not in by_id(c)


def test_front_door_hint_resolves_a_symmetric_house():
    """A bare rectangle fits the plan equally well turned 180 degrees; only the hint tells."""
    house = plan()
    house.walls = house.walls[:4]
    house.openings = house.openings[:1]
    house.rooms = house.rooms[:1]
    faces = [
        ((0.1, 0.1), (9.9, 0.1)),
        ((0.1, 5.9), (9.9, 5.9)),
        ((0.1, 0.1), (0.1, 5.9)),
        ((9.9, 0.1), (9.9, 5.9)),
    ]
    for yaw in (TRUE[1], TRUE[1] + math.pi):
        params = (TRUE[0], yaw, TRUE[2])
        layout, _ = survey(params, faces, openings=False)
        blind, _ = cal.calibrate(house, 1, layout, "video")
        assert not blind.fit.reliable and "another place or orientation" in (
            blind.fit.reason or ""
        )
        start = cal.to_survey(params, np.array([[1.45, 5.3]]))[
            0
        ]  # just inside the front door
        c, _ = cal.calibrate(house, 1, layout, "video", start=start)
        assert c.fit.method == "front_door"
        got = math.radians(c.fit.yaw_deg) % (2 * math.pi)
        assert got == pytest.approx(yaw % (2 * math.pi), abs=math.radians(0.5))


def test_point_pairs_fix_a_registration_by_hand():
    picked = np.array([[0.1, 0.1], [9.9, 0.1], [9.9, 5.9]])
    q = cal.to_survey(TRUE, picked)
    s, theta, t = cal.similarity_from_pairs(q, picked)
    assert (s, theta) == (pytest.approx(TRUE[0]), pytest.approx(TRUE[1]))
    assert t == pytest.approx(TRUE[2])
    layout, cloud = survey()
    c, _ = cal.calibrate(plan(), 1, layout, "video", cloud, pairs=(q[:2], picked[:2]))
    assert c.fit.method == "pairs" and c.fit.reliable
    assert by_id(c)["wall_length:stub"].measured == pytest.approx(2.8, abs=0.03)
    with pytest.raises(ValueError, match="2 or 3"):
        cal.similarity_from_pairs(q[:1], picked[:1])


def test_a_survey_of_another_building_is_unreliable_and_unmeasured():
    triangle = [((0, 0), (8, 0)), ((8, 0), (4, 7)), ((4, 7), (0, 0)), ((2, 1), (6, 1))]
    layout, _ = survey(faces=triangle, openings=False)
    c, _ = cal.calibrate(plan(), 1, layout, "video")
    assert not c.fit.reliable and c.fit.reason and c.measurements == []


def test_a_survey_seen_from_one_corner_is_ambiguous():
    """One room corner fits every corner of the plan."""
    layout, _ = survey(
        faces=[((0.1, 0.1), (2.0, 0.1)), ((0.1, 0.1), (0.1, 2.0))], openings=False
    )
    c, _ = cal.calibrate(plan(), 1, layout, "video")
    assert not c.fit.reliable and "another place" in (c.fit.reason or "")


@pytest.fixture
def project(tmp_path, monkeypatch) -> str:
    monkeypatch.setenv("SCAENOGRAPHIA_DATA", str(tmp_path))
    pid = "c" * 32
    assert variant_store.save_base(pid, plan()) == 1
    layout, cloud = survey()
    c, _ = cal.calibrate(plan(), 1, layout, "video", cloud)
    cal.save(pid, c)
    return pid


def test_accepting_creates_a_base_and_rebases_the_variants(project):
    keeps = variant_store.create(
        project, "Study renamed", 1, [RenameRoom(room_id="r1", label="Office")]
    )
    clash = variant_store.create(project, "Niche at the stub end", 1, [
        AddOpening(opening=Opening(id="niche", wall_id="stub", type="archway", offset=2.5, width=0.4, height=2.0)),
    ])  # fmt: skip
    ids = [
        "wall_length:stub",
        "opening_offset:win",
        "sill_height:win",
        "head_height:win",
        "ceiling_height:r1",
    ]
    result = cal.accept(project, ids)

    assert result.version == 2 and result.rebased == [keeps.id]
    assert [k.variant_id for k in result.kept] == [
        clash.id
    ] and "past the end" in result.kept[0].error
    new = variant_store.load_base(project, 2)
    walls = {w.id: w for w in new.walls}
    assert walls["stub"].length == pytest.approx(2.8, abs=0.03)
    win = next(o for o in new.openings if o.id == "win")
    assert (win.offset, win.sill, win.sill + win.height) == (
        pytest.approx(5.2, abs=0.03), pytest.approx(0.85, abs=0.03), pytest.approx(2.05, abs=0.03))  # fmt: skip
    assert {w: walls[w].height for w in ("left", "part")} == pytest.approx(
        {"left": 2.6, "part": 2.7}, abs=0.03
    )
    assert walls["right"].height == 2.7  # not the study's

    moved = variant_store.get(project, keeps.id)
    assert moved.base_version == 2 and moved.ops == keeps.ops  # same ops, new base
    r = resolve(new, moved.ops)
    assert next(x for x in r.rooms if x.id == "r1").label == "Office"
    assert (
        variant_store.get(project, clash.id).base_version == 1
    )  # untouched, for review

    record = json.loads(
        (
            variant_store.project_dir(project) / "bases" / "2.corrections.json"
        ).read_text()
    )
    assert (
        record["parent"] == 1
        and record["measurements"] == ids
        and len(record["ops"]) >= 3
    )
    with pytest.raises(cal.StaleCalibration):  # measured against base 1
        cal.accept(project, ids)


def test_accept_rejects_unknown_ids(project):
    with pytest.raises(ValueError, match="unknown"):
        cal.accept(project, ["wall_length:nope"])
    assert variant_store.base_versions(project) == [1]


def test_set_wall_height_keeps_openings_inside():
    with pytest.raises(OpError, match="cut openings"):
        replay(plan(), [SetWallHeight(wall_id="bottom", height=2.0)])
    assert (
        replay(plan(), [SetWallHeight(wall_id="bottom", height=2.4)]).walls[2].height
        == 2.4
    )


def _roomplan_usdz(path, walls, openings, height=2.5):
    """A RoomPlan-like USDZ: y up, metres, upright boxes named Wall0.., Door0.., Window0..."""
    from pxr import Gf, Usd, UsdGeom, UsdUtils

    usda = path.with_suffix(".usda")
    stage = Usd.Stage.CreateNew(str(usda))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.Xform.Define(stage, "/Room")

    def box(name, a, b, bottom, h, thick):
        (ax, ay), (bx, by) = a, b
        cube = UsdGeom.Cube.Define(stage, f"/Room/{name}_grp/{name}")
        cube.GetSizeAttr().Set(1.0)  # USD's default cube is 2 units
        x = UsdGeom.Xformable(cube)
        # USD is right-handed y up: seen from above, plan x is USD x and plan y is USD +z
        x.AddTranslateOp().Set(Gf.Vec3d((ax + bx) / 2, bottom + h / 2, (ay + by) / 2))
        x.AddRotateYOp().Set(
            math.degrees(math.atan2(-(by - ay), bx - ax))
        )  # +x -> (dx, 0, dz)
        x.AddScaleOp().Set(Gf.Vec3f(math.dist(a, b), h, thick))

    for i, (a, b) in enumerate(walls):
        box(f"Wall{i}", a, b, 0.0, height, 0.02)
    for name, a, b, bottom, h in openings:
        box(name, a, b, bottom, h, 0.05)
    stage.Save()
    UsdUtils.CreateNewUsdzPackage(str(usda), str(path))
    return path


def test_roomplan_scan_imports_walls_openings_and_heights(tmp_path):
    from scaenographia.reconstruction.roomplan import load_roomplan

    walls = [((0, 0), (5, 0)), ((5, 0), (5, 4)), ((5, 4), (0, 4)), ((0, 4), (0, 0))]
    usdz = _roomplan_usdz(tmp_path / "scan.usdz", walls, [
        ("Door0", (1, 4), (1.9, 4), 0.0, 2.0), ("Window0", (5, 1), (5, 2.5), 0.9, 1.2),
    ])  # fmt: skip
    layout = load_roomplan(usdz)
    lengths = sorted(
        round(math.dist(w["a"][:2], w["b"][:2]), 3) for w in layout["walls"]
    )
    assert lengths == [4, 4, 5, 5] and {
        round(w["height"], 3) for w in layout["walls"]
    } == {2.5}
    (door,), (window,) = layout["doors"], layout["windows"]
    assert (door["width"], door["height"]) == (pytest.approx(0.9), pytest.approx(2.0))
    assert window["center"][2] == pytest.approx(0.9 + 0.6) and window[
        "width"
    ] == pytest.approx(1.5)
    w = layout["walls"][door["wall_id"]]
    # on the wall it is in; the survey frame is right-handed z up, so its y is the plan's -y
    assert {round(w["a"][1], 3), round(w["b"][1], 3)} == {-4.0}


def test_roomplan_goes_through_the_same_review(tmp_path):
    """A scan of the study (inner faces, ceiling 2.50 m) against the plan."""
    from scaenographia.reconstruction.roomplan import load_roomplan

    house = plan()
    faces = [
        ((0.1, 0.1), (3.9, 0.1)),
        ((3.9, 0.1), (3.9, 5.9)),
        ((3.9, 5.9), (0.1, 5.9)),
        ((0.1, 5.9), (0.1, 0.1)),
    ]
    usdz = _roomplan_usdz(
        tmp_path / "study.usdz", faces, [("Door0", (1.0, 5.9), (1.9, 5.9), 0.0, 2.1)]
    )
    c, _ = cal.calibrate(house, 1, load_roomplan(usdz), "roomplan")
    assert c.fit.reliable and c.fit.scale == pytest.approx(1.0, abs=0.01)
    m = by_id(c)
    assert (
        m["ceiling_height:r1"].measured == pytest.approx(2.5, abs=0.01)
        and m["ceiling_height:r1"].differs
    )
    assert m["wall_length:left"].measured == pytest.approx(6.0, abs=0.03)
    assert m["opening_width:front"].measured == pytest.approx(0.9, abs=0.02)


def test_stage_and_api_review_flow(tmp_path, monkeypatch):
    """calibrate stage on files -> GET calibration -> pairs re-run -> accept -> glTF with the cloud."""
    import fakeredis
    from fastapi.testclient import TestClient

    from scaenographia.api.main import app, get_redis
    from scaenographia.reconstruction.vggt_recon import write_ply
    from scaenographia.worker.stages import STAGES

    monkeypatch.setenv("SCAENOGRAPHIA_DATA", str(tmp_path))
    app.dependency_overrides[get_redis] = lambda: fakeredis.FakeRedis()
    client = TestClient(app)
    try:
        pid = client.post("/projects", json={"name": "flat"}).json()["id"]
        assert client.get(f"/projects/{pid}/calibration").status_code == 404
        assert (
            client.post(
                f"/projects/{pid}/bases", json=plan().model_dump(mode="json")
            ).status_code
            == 201
        )
        variant = client.post(f"/projects/{pid}/variants", json={"name": "A"}).json()
        layout, cloud = survey()
        root = tmp_path / pid
        (root / "layout" / "layout.json").write_text(json.dumps(layout))
        write_ply(
            root / "layout" / "points_z_up.ply",
            cloud,
            np.full((len(cloud), 3), 200, np.uint8),
        )

        result = STAGES["calibrate"](pid, {})
        assert result["reliable"] and result["differences"] == 5
        got = client.get(f"/projects/{pid}/calibration").json()
        assert got["cloud"] == "calibration/points_plan.ply" and got["cameras"] == []

        # manual pairs: overlay points (here: where the survey's corners landed) -> plan corners
        corners = [[0.1, 0.1], [9.9, 5.9]]
        landed = apply((got["fit"]["scale"], math.radians(got["fit"]["yaw_deg"]), np.array(got["fit"]["translation"])),
                       cal.to_survey(TRUE, np.array(corners)))  # fmt: skip
        result = STAGES["calibrate"](
            pid,
            {"pairs": [[p.tolist(), q] for p, q in zip(landed, corners, strict=True)]},
        )
        assert (
            result["reliable"]
            and client.get(f"/projects/{pid}/calibration").json()["fit"]["method"]
            == "pairs"
        )

        r = client.post(
            f"/projects/{pid}/calibration/accept", json={"ids": ["wall_length:stub"]}
        )
        assert (
            r.status_code == 201
            and r.json()["version"] == 2
            and r.json()["rebased"] == [variant["id"]]
        )
        stale = client.post(
            f"/projects/{pid}/calibration/accept", json={"ids": ["wall_length:stub"]}
        )
        assert stale.status_code == 409

        glb = client.get(
            f"/projects/{pid}/variants/{variant['id']}/export.glb?reference_cloud=true"
        )
        assert glb.status_code == 200
        n = int.from_bytes(glb.content[12:16], "little")
        doc = json.loads(glb.content[20 : 20 + n])
        points = next(m for m in doc["meshes"] if m["name"] == "reference.points")[
            "primitives"
        ][0]
        assert points["mode"] == 0 and "COLOR_0" in points["attributes"]
        assert "KHR_materials_unlit" in doc["extensionsUsed"]
        assert any(x["name"] == "Reference" for x in doc["nodes"])

        up = client.post(
            f"/projects/{pid}/roomplan", files={"file": ("Room.USDZ", b"usdz")}
        )
        assert up.status_code == 201 and up.json()["path"] == "inputs/roomplan.usdz"
        assert (
            client.post(
                f"/projects/{pid}/roomplan", files={"file": ("r.obj", b"x")}
            ).status_code
            == 415
        )
    finally:
        app.dependency_overrides.clear()


def test_camera_path_lands_on_the_plan_and_drives_the_front_door_hint(
    tmp_path, monkeypatch
):
    from scaenographia.worker.stages import STAGES

    monkeypatch.setenv("SCAENOGRAPHIA_DATA", str(tmp_path))
    pid = "d" * 32
    variant_store.save_base(pid, plan())
    root = variant_store.project_dir(pid)
    layout, _ = survey()
    layout["recon_to_layout"] = np.eye(4).tolist()  # recon frame = survey frame here
    (root / "layout").mkdir()
    (root / "layout" / "layout.json").write_text(json.dumps(layout))
    walk = [
        (1.45, 5.4),
        (2.0, 3.0),
        (5.5, 3.0),
    ]  # in at the front door, through the study
    names = [
        "000003.jpg",
        "000001.jpg",
        "000002.jpg",
    ]  # poses need not be in time order
    centres = [[*cal.to_survey(TRUE, np.array([p]))[0], 1.5] for p in walk]
    poses = {"images": [{"name": n, "qvec": [1, 0, 0, 0], "tvec": [-c for c in centre]}
                        for n, centre in zip(names, centres, strict=True)]}  # fmt: skip
    (root / "recon").mkdir()
    (root / "recon" / "poses.json").write_text(json.dumps(poses))
    (root / "frames").mkdir()
    times = {"000001.jpg": 0.5, "000002.jpg": 1.0, "000003.jpg": 0.0}
    (root / "frames" / "index.json").write_text(
        json.dumps({"frames": [{"file": f, "t": t} for f, t in times.items()]})
    )

    result = STAGES["calibrate"](pid, {"front_door": True})
    assert result["reliable"]
    c = cal.load(pid)
    assert c.fit.method == "front_door"
    assert [p.file for p in c.cameras] == [
        "000003.jpg",
        "000001.jpg",
        "000002.jpg",
    ]  # by time
    got = np.array([[p.x, p.y] for p in c.cameras])
    assert np.abs(got - np.array(walk)).max() < 0.05


def test_no_ceiling_in_view_gives_no_ceiling_height():
    """A walkthrough that never looks up: floor plus wall points; a band of wall is not a
    ceiling (the real walkthrough read 0.86 m here before this check)."""
    rng = np.random.default_rng(1)
    floor = np.c_[rng.uniform(0, 4, (3000, 2)), rng.normal(0, 0.005, 3000)]
    wall = np.c_[
        rng.uniform(0, 4, 4000), np.full(4000, 0.05), rng.uniform(0, 1.9, 4000)
    ]
    assert cal.cloud_height(np.r_[floor, wall]) is None
    ceiling = np.c_[rng.uniform(0, 4, (1500, 2)), np.full(1500, 2.55)]
    height, conf = cal.cloud_height(np.r_[floor, wall, ceiling])
    assert height == pytest.approx(2.55, abs=0.01) and conf > 0.9
