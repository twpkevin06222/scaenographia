import json
from pathlib import Path

import numpy as np
import pytest

from scaenographia.reconstruction import register as rg
from scaenographia.scene.legacy import Scene

FIXTURES = Path(__file__).parent / "fixtures"
PLAN = Scene.model_validate_json((FIXTURES / "legacy_apartment.json").read_text())


def plan_points(scene=PLAN):
    return rg.sample_segments([(np.array(w.a), np.array(w.b)) for w in scene.walls])


def to_layout(true, plan_xy):
    """Inverse of layout -> plan for known (s, theta, t): what the video's layout frame sees."""
    s, theta, t = true
    m = s * rg._rot(theta) @ rg.FLIP
    return (plan_xy - t) @ np.linalg.inv(m).T


@pytest.mark.parametrize(
    "true", [(1.0, 0.0, np.array([0.0, 0.0])), (1.12, np.radians(90), np.array([3.1, -2.0])),
             (0.88, np.radians(183), np.array([-1.0, 6.5]))],
)  # fmt: skip
def test_register_recovers_a_partial_noisy_view(true):
    rng = np.random.default_rng(0)
    seen = [
        w for w in PLAN.walls if w.id in {"w1", "w5", "w6", "w7"}
    ]  # the living room only
    pts = rg.sample_segments([(np.array(w.a), np.array(w.b)) for w in seen])
    pts = pts + rng.normal(scale=0.02, size=pts.shape)
    clutter = rng.uniform([0.5, 0.5], [4.5, 3.5], size=(60, 2))  # furniture edges etc.
    video = to_layout(true, np.concatenate([pts, clutter]))
    r = rg.register(video, plan_points())
    s, theta, t = r["scale"], np.radians(r["yaw_deg"]), np.array(r["translation"])
    assert s == pytest.approx(true[0], rel=0.02)
    assert np.allclose(rg.apply((s, theta, t), video[: len(pts)]), pts, atol=0.06)
    assert r["inlier_ratio"] > 0.8 and r["median_residual_m"] < 0.05


def test_walls_outside_the_plan_are_not_scored():
    seen = [w for w in PLAN.walls if w.id in {"w1", "w5", "w6", "w7"}]
    pts = rg.sample_segments([(np.array(w.a), np.array(w.b)) for w in seen])
    porch = rg.sample_segments(
        [(np.array([0.0, -2.0]), np.array([5.0, -2.0]))]
    )  # seen through glass
    true = (1.0, np.radians(90), np.array([1.0, 2.0]))
    r = rg.register(to_layout(true, np.concatenate([pts, porch])), plan_points())
    assert r["inlier_ratio"] > 0.95  # 78% if the porch were scored
    assert r["outside_ratio"] == pytest.approx(
        len(porch) / (len(pts) + len(porch)), abs=0.02
    )


def test_register_refuses_without_walls():
    with pytest.raises(ValueError, match="not enough wall geometry"):
        rg.register(np.zeros((5, 2)), plan_points())


def test_layout_to_plan_matrix_matches_the_2d_map():
    s, theta, t = 1.1, np.radians(30), np.array([2.0, -1.0])
    m = rg.layout_to_plan_matrix(s, theta, t)
    q = np.array([[1.0, 2.0, 0.5], [-3.0, 0.5, 2.0]])
    out = q @ m[:3, :3].T + m[:3, 3]
    assert np.allclose(out[:, :2], rg.apply((s, theta, t), q[:, :2])) and np.allclose(
        out[:, 2], s * q[:, 2]
    )
    assert m[3].tolist() == [0, 0, 0, 1]
    assert np.linalg.det(m[:2, :2]) < 0  # mirrored: the plan's y points south


def write_project(root: Path, true, cams_plan, sofa_plan_xy, sofa_yaw_plan_deg):
    """A project whose layout/recon frames relate to the fixture plan by known transforms."""
    s, theta, _ = true
    for d in ("scene", "layout", "recon", "frames"):
        (root / d).mkdir(parents=True, exist_ok=True)
    plan = PLAN.model_copy(
        update={"objects": [o for o in PLAN.objects if o.source != "video"]}
    )
    plan = plan.model_copy(
        update={
            "objects": [
                *plan.objects,
                plan.objects[0].model_copy(update={"id": "p1", "source": "prompt"}),
            ]
        }
    )
    (root / "scene" / "scene.json").write_text(plan.model_dump_json())
    seen = [w for w in PLAN.walls if w.id in {"w1", "w5", "w6", "w7"}]
    walls = [
        {
            "id": i,
            "a": [*to_layout(true, np.array([w.a]))[0], 0],
            "b": [*to_layout(true, np.array([w.b]))[0], 0],
        }
        for i, w in enumerate(seen)
    ]
    door_xy = to_layout(true, np.array([[2.0, 0.0]]))[
        0
    ]  # 0.9 m door in w1, centred at x = 2
    door = {
        "wall_id": 0,
        "center": [*door_xy, 1.05 / s],
        "width": 0.9 / s,
        "height": 2.1 / s,
    }
    sofa_xy = to_layout(true, np.array([sofa_plan_xy]))[0]
    # plan yaw = theta - layout yaw (the mirror reverses the sense of rotation)
    box = {"category": "sofa", "center": [*sofa_xy, 0.4 / s], "size": [2 / s, 0.9 / s, 0.8 / s],
           "yaw": float(theta - np.radians(sofa_yaw_plan_deg))}  # fmt: skip
    k, rz = (
        0.5,
        rg._rot(np.radians(40)),
    )  # recon -> layout: scale 0.5, yaw 40 deg, shift
    r2l = np.eye(4)
    r2l[:2, :2], r2l[2, 2], r2l[:3, 3] = k * rz, k, [1.0, 2.0, -0.3]
    (root / "layout" / "layout.json").write_text(
        json.dumps(
            {
                "walls": walls,
                "doors": [door],
                "boxes": [box],
                "recon_to_layout": r2l.tolist(),
            }
        )
    )
    cams_layout = np.c_[
        to_layout(true, np.array(cams_plan)),
        np.full(len(cams_plan), 1.5 / s),
        np.ones(len(cams_plan)),
    ]
    cams_recon = cams_layout @ np.linalg.inv(r2l).T
    names = [f"{i:06d}.jpg" for i in range(1, len(cams_plan) + 1)]
    images = [
        {"name": n, "qvec": [1, 0, 0, 0], "tvec": (-c[:3]).tolist()}
        for n, c in zip(names, cams_recon, strict=True)
    ]
    (root / "recon" / "poses.json").write_text(json.dumps({"images": images}))
    (root / "frames" / "index.json").write_text(
        json.dumps({"frames": [{"file": n, "t": 0.5 * i} for i, n in enumerate(names)]})
    )


def test_register_stage_writes_capture_and_video_objects(tmp_path, monkeypatch):
    from scaenographia.storage import project_dir
    from scaenographia.worker.stages import STAGES

    monkeypatch.setenv("SCAENOGRAPHIA_DATA", str(tmp_path))
    pid = "0" * 32
    true = (1.1, np.radians(90), np.array([3.0, -2.0]))
    cams = [[1.0, 2.0], [2.0, 2.0], [3.5, 1.5]]
    write_project(
        project_dir(pid), true, cams, sofa_plan_xy=[2.5, 3.4], sofa_yaw_plan_deg=180
    )
    for _ in range(2):  # rerunning replaces the video objects rather than adding more
        result = STAGES["register"](pid, {})
    assert result["inlier_ratio"] > 0.9 and result["scale"] == pytest.approx(
        1.1, rel=0.02
    )
    scene = Scene.model_validate_json(
        (project_dir(pid) / "scene" / "scene.json").read_text()
    )
    traj = np.array(scene.capture.trajectory)
    assert np.allclose(traj[:, :2], cams, atol=0.05) and traj[:, 2].tolist() == [
        0.0,
        0.5,
        1.0,
    ]
    assert scene.capture.frame_index == [1, 2, 3]
    video = [o for o in scene.objects if o.source == "video"]
    assert [o.id for o in video] == ["video-sofa-1"] and video[0].room_id == "living"
    assert video[0].pos == pytest.approx((2.5, 3.4, 0.0), abs=0.05)
    assert video[0].bbox == pytest.approx((2.0, 0.9, 0.8), rel=0.03)
    assert video[0].yaw_deg == pytest.approx(180, abs=1)
    assert video[0].asset == "assets/models/sofa.glb"
    kept = {o.id for o in PLAN.objects if o.source != "video"} | {"p1"}
    assert {
        o.id for o in scene.objects if o.source != "video"
    } == kept  # plan/prompt objects kept
    fit = json.loads((project_dir(pid) / "scene" / "registration.json").read_text())
    assert fit["accepted"] and fit["inlier_ratio"] > 0.9 and "video_walls" not in result
    # the video's walls land on the plan's (the living room's four walls)
    living = {w.id: w for w in PLAN.walls if w.id in {"w1", "w5", "w6", "w7"}}
    for x0, y0, x1, y1 in fit["video_walls"]:
        assert any(
            np.allclose([x0, y0, x1, y1], [*w.a, *w.b], atol=0.1)
            for w in living.values()
        )
    assert np.allclose(fit["cameras"], cams, atol=0.05)
    (door,) = fit["video_openings"]  # SpatialLM's door, on the plan
    x0, y0, x1, y1 = door["segment"]
    assert sorted([x0, x1]) == pytest.approx([1.55, 2.45], abs=0.05) and [
        y0,
        y1,
    ] == pytest.approx([0, 0], abs=0.05)
    assert (door["type"], door["width"], door["height"], door["sill"]) == pytest.approx(
        ("door", 0.9, 2.1, 0), abs=0.05
    )


def test_register_stage_refuses_a_bad_fit(tmp_path, monkeypatch):
    from scaenographia.storage import project_dir
    from scaenographia.worker.stages import STAGES

    monkeypatch.setenv("SCAENOGRAPHIA_DATA", str(tmp_path))
    pid = "0" * 32
    write_project(
        project_dir(pid), (1.0, 0.0, np.zeros(2)), [[1.0, 2.0]], [2.5, 3.4], 0
    )
    layout = json.loads((project_dir(pid) / "layout" / "layout.json").read_text())
    rng = np.random.default_rng(0)
    layout["walls"] = [
        {"a": [*rng.uniform(-20, 20, 2), 0], "b": [*rng.uniform(-20, 20, 2), 0]}
        for _ in range(6)
    ]
    (project_dir(pid) / "layout" / "layout.json").write_text(json.dumps(layout))
    with pytest.raises(ValueError, match="registration is unreliable"):
        STAGES["register"](pid, {})
    fit = json.loads((project_dir(pid) / "scene" / "registration.json").read_text())
    assert not fit["accepted"] and "unreliable" in fit["reason"]
    assert (
        len(fit["video_walls"]) == 6 and len(fit["cameras"]) == 1
    )  # the refused fit, to inspect


def test_spatiallm_categories_map_to_real_catalogue_items():
    from scaenographia.placement.solver import load_catalog

    assert set(rg.SPATIALLM_TO_CATALOG.values()) <= set(load_catalog())
    spatiallm = (
        Path(__file__).parents[1] / "third_party/SpatialLM/inference.py"
    ).read_text()
    assert all(f'"{c}"' in spatiallm for c in rg.SPATIALLM_TO_CATALOG), (
        "not a SpatialLM category"
    )


@pytest.mark.parametrize(
    ("true", "cams", "match"),
    [((2.0, 0.0, np.zeros(2)), [[1.0, 2.0]], r"outside \(0.7, 1.4\)"),  # plan off by 2x
     ((1.0, 0.0, np.zeros(2)), [[1.0, 2.0], [30.0, 30.0], [31.0, 30.0]], "of the camera path")],
)  # fmt: skip
def test_register_stage_refuses_implausible_fits(
    tmp_path, monkeypatch, true, cams, match
):
    from scaenographia.storage import project_dir
    from scaenographia.worker.stages import STAGES

    monkeypatch.setenv("SCAENOGRAPHIA_DATA", str(tmp_path))
    pid = "0" * 32
    write_project(project_dir(pid), true, cams, [2.5, 3.4], 0)
    with pytest.raises(ValueError, match=match):
        STAGES["register"](pid, {})
    if "camera" in match:  # the override still works
        assert (
            STAGES["register"](pid, {"min_cameras_inside": 0})["cameras_inside"] < 0.5
        )
