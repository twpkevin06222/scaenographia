import json
from types import SimpleNamespace

import numpy as np
import pytest

from scaenographia.reconstruction import spatiallm_layout as sl
from scaenographia.reconstruction import vggt_recon as vr
from scaenographia.storage import project_dir
from scaenographia.worker.stages import STAGES

ROOM = (4.0, 3.0, 2.6)  # x, y, z in metres


def room_cloud(rng, n=60_000):
    """Points on the floor, ceiling and four walls of an axis-aligned room, z up, floor z = 0."""
    w, d, h = ROOM
    u = rng.uniform(size=(n, 2))
    faces = rng.integers(0, 6, n)
    p = np.zeros((n, 3))
    for f, (a, b, fixed_axis, value) in enumerate(
        [
            (w, d, 2, 0),
            (w, d, 2, h),
            (w, h, 1, 0),
            (w, h, 1, d),
            (d, h, 0, 0),
            (d, h, 0, w),
        ]
    ):
        m = faces == f
        free = [i for i in range(3) if i != fixed_axis]
        p[m, free[0]], p[m, free[1]], p[m, fixed_axis] = u[m, 0] * a, u[m, 1] * b, value
    return p + rng.normal(scale=0.005, size=p.shape)


def test_align_recovers_z_up_metres_and_wall_axes():
    rng = np.random.default_rng(0)
    xyz = room_cloud(rng)
    centres = np.column_stack(
        [np.linspace(1, 3, 20), np.full(20, 1.5), np.full(20, 1.5)]
    )
    # Recon frame: OpenCV-like (y down), yawed 25 degrees, tilted, 0.3 units per metre, shifted.
    tilt = sl._rotation_between(
        np.array([0, 0, 1.0]),
        np.array([0.05, -1, 0.03]) / np.linalg.norm([0.05, -1, 0.03]),
    )
    r = tilt @ sl._rot_z(np.radians(25))
    to_recon = lambda p: 0.3 * p @ r.T + np.array([5.0, -2, 1])
    cam_up = r @ np.array([0, 0, 1.0]) + rng.normal(
        scale=0.02, size=3
    )  # held only roughly upright
    m = sl.align(
        to_recon(xyz), to_recon(centres), cam_up / np.linalg.norm(cam_up),
        normals_fn=lambda p: sl.open3d_normals(p, 0.02),
    )  # fmt: skip
    out = to_recon(xyz) @ m[:3, :3].T + m[:3, 3]
    assert np.percentile(out[:, 2], 1) == pytest.approx(0, abs=0.05)  # floor at z = 0
    assert np.percentile(out[:, 2], 99) == pytest.approx(
        ROOM[2], abs=0.08
    )  # metric via camera height
    spans = sorted(
        np.ptp(out[:, :2], axis=0)
    )  # walls along x/y: the footprint is not inflated
    assert spans == pytest.approx(sorted(ROOM[:2]), abs=0.08)


def test_floor_is_under_the_cameras_not_the_lowest_ground():
    rng = np.random.default_rng(2)
    room = room_cloud(rng, 30_000)
    # dense ground 0.7 m lower outside the front wall (a porch seen through glass)
    porch = np.column_stack(
        [
            rng.uniform(0, 4, 20_000),
            rng.uniform(-3, -0.5, 20_000),
            np.full(20_000, -0.7),
        ]
    )
    centres = np.column_stack(
        [np.linspace(1, 3, 20), np.full(20, 1.5), np.full(20, 1.5)]
    )
    floor = sl.floor_height(np.concatenate([room, porch]), centres, 0.02)
    assert floor == pytest.approx(0, abs=0.03)


def test_align_refuses_cameras_below_the_floor():
    rng = np.random.default_rng(1)
    xyz = room_cloud(rng, 20_000)
    with pytest.raises(ValueError, match="metres_per_unit"):
        sl.align(xyz, np.array([[1, 1, -1.0]]), np.array([0, 0, 1.0]))
    m = sl.align(
        xyz, np.array([[1, 1, -1.0]]), np.array([0, 0, 1.0]), metres_per_unit=2.0
    )
    assert np.cbrt(np.linalg.det(m[:3, :3])) == pytest.approx(2.0)


def test_manhattan_yaw_folds_wall_normals():
    a = np.radians(30)
    normals = np.array(
        [[np.cos(a + k * np.pi / 2), np.sin(a + k * np.pi / 2), 0] for k in range(4)]
        * 50
    )
    assert np.degrees(sl.manhattan_yaw(normals)) == pytest.approx(30, abs=1)


def fake_layout():
    wall = SimpleNamespace(
        id=0, ax=0, ay=0, az=0, bx=4, by=0, bz=0, height=2.6, thickness=0.1
    )
    door = SimpleNamespace(
        id=0, wall_id=0, position_x=1, position_y=0, position_z=1, width=0.9, height=2
    )
    box = SimpleNamespace(id=0, class_name="sofa", position_x=2, position_y=1, position_z=0.4,
                          angle_z=1.57, scale_x=2, scale_y=0.9, scale_z=0.8)  # fmt: skip
    return SimpleNamespace(walls=[wall], doors=[door], windows=[], bboxes=[box])


def test_layout_stage_writes_aligned_cloud_and_layout(tmp_path, monkeypatch):
    monkeypatch.setenv("SCAENOGRAPHIA_DATA", str(tmp_path))
    pid = "0" * 32
    recon = project_dir(pid) / "recon"
    recon.mkdir(parents=True)
    rng = np.random.default_rng(2)
    flip = np.diag([1.0, -1, -1])  # z up -> OpenCV y down camera frame as the world
    xyz = room_cloud(rng, 20_000) @ flip.T
    vr.write_ply(recon / "points.ply", xyz, np.zeros_like(xyz, np.uint8))
    # Upright cameras 1.5 m above the floor looking along +x. In this y-down world the camera's
    # y axis (down) is world +z, so its rows are: x = world y, y = world z, z = world x.
    r = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0.0]])
    q = vr.quat_wxyz(r[None])[0].tolist()
    images = [
        {"qvec": q, "tvec": (-r @ (flip @ [x, 1.5, 1.5])).tolist()}
        for x in (1.0, 2.0, 3.0)
    ]
    (recon / "poses.json").write_text(json.dumps({"images": images}))
    seen = {}

    def fake_detect(
        tok, model, aligned, rgb, detect_type, categories, seed, max_points
    ):
        seen["z"] = np.percentile(aligned[:, 2], [1, 99])
        seen["max_points"] = max_points
        return fake_layout(), "wall_0=Wall(...)", len(aligned), seed

    monkeypatch.setattr(sl, "load_model", lambda: ("tok", "model"))
    monkeypatch.setattr(sl, "detect", fake_detect)
    result = STAGES["layout"](pid, {"max_points": 1234})
    assert seen["max_points"] == 1234
    assert result == {
        "walls": 1,
        "doors": 1,
        "windows": 0,
        "boxes": 1,
        "layout": "layout/layout.json",
    }
    assert seen["z"] == pytest.approx(
        [0, ROOM[2]], abs=0.08
    )  # SpatialLM got z up, metres
    out = json.loads((project_dir(pid) / "layout" / "layout.json").read_text())
    assert out["boxes"][0] == {
        "id": 0,
        "category": "sofa",
        "center": [2, 1, 0.4],
        "yaw": 1.57,
        "size": [2, 0.9, 0.8],
    }
    assert out["walls"][0]["b"] == [4, 0, 0] and out["doors"][0]["wall_id"] == 0
    assert np.array(out["recon_to_layout"]).shape == (4, 4) and out[
        "scale"
    ] == pytest.approx(1, abs=0.05)
    assert (project_dir(pid) / "layout" / "points_z_up.ply").exists()


def test_layout_stage_needs_a_reconstruction(tmp_path, monkeypatch):
    monkeypatch.setenv("SCAENOGRAPHIA_DATA", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="run reconstruct first"):
        STAGES["layout"]("0" * 32, {})
