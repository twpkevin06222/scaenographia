import numpy as np
import pytest

from scaenographia.reconstruction import splat as sp


def random_splat(n=50, seed=0):
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(n, 4))
    s = {f: rng.normal(size=n) for f in sp.FIELDS}
    s |= {f"rot_{i}": q[:, i] for i in range(4)}
    s |= {f"scale_{i}": rng.uniform(-4, -1, n) for i in range(3)}
    return s


def covariances(s):
    r = sp._quat_to_mat(np.stack([s[f"rot_{i}"] for i in range(4)], 1))
    d = np.exp(np.stack([s[f"scale_{i}"] for i in range(3)], 1))
    return np.einsum("nij,nj,nkj->nik", r, d**2, r)


def test_quaternions_round_trip():
    q = np.random.default_rng(1).normal(size=(200, 4))
    r = sp._quat_to_mat(q)
    assert np.allclose(sp._quat_to_mat(sp._mat_to_quat(r)), r, atol=1e-9)


@pytest.mark.parametrize("mirror", [False, True])
def test_bake_moves_every_gaussian_exactly(mirror):
    s = random_splat()
    c, si = np.cos(0.7), np.sin(0.7)
    m = np.eye(4)
    m[:3, :3] = (
        1.3
        * np.array([[c, -si, 0], [si, c, 0], [0, 0, 1]])
        @ np.diag([1, -1 if mirror else 1, 1])
    )
    m[:3, 3] = [2, -1, 0.5]
    out = sp.bake(s, m)
    xyz = np.stack([s["x"], s["y"], s["z"]], 1) @ m[:3, :3].T + m[:3, 3]
    assert np.allclose(np.stack([out["x"], out["y"], out["z"]], 1), xyz)
    a = m[:3, :3]
    assert np.allclose(covariances(out), a @ covariances(s) @ a.T)  # same shape, moved
    r = sp._quat_to_mat(np.stack([out[f"rot_{i}"] for i in range(4)], 1))
    assert np.allclose(np.linalg.det(r), 1)  # a proper rotation even through a mirror
    assert all(np.array_equal(out[f], s[f]) for f in ("f_dc_0", "opacity"))


def test_splat_ply_round_trips(tmp_path):
    s = random_splat()
    sp.write_splat(tmp_path / "s.ply", s)
    back = sp.read_splat(tmp_path / "s.ply")
    assert all(np.allclose(back[f], s[f], atol=1e-5) for f in sp.FIELDS)


def test_depth_targets_keep_the_nearest_point_per_cell():
    k = np.array(
        [[[10.0, 0, 8], [0, 10.0, 8], [0, 0, 1]]]
    )  # 16 x 16 image, two 8 px cells a side
    pts = np.array([
        [-0.4, -0.4, 2.0], [-0.4, -0.4, 5.0],  # top-left cell: a near wall in front of a far one
        [0.4, 0.4, 3.0],  # bottom-right cell
        [0.0, 0.0, -1.0],  # behind the camera
        [5.0, 0.0, 1.0],  # off to the side
    ])  # fmt: skip
    (d,) = sp.depth_targets(np.eye(4)[None], k, [(16, 16)], pts)
    assert d.tolist() == [[2.0, 0.0], [0.0, 3.0]]  # 0: nothing seen there


def test_splat_stage_places_the_splat_and_register_keeps_it_placed(
    tmp_path, monkeypatch
):
    import json

    from test_register import write_project

    from scaenographia.reconstruction import vggt_recon
    from scaenographia.storage import project_dir
    from scaenographia.worker.stages import STAGES

    monkeypatch.setenv("SCAENOGRAPHIA_DATA", str(tmp_path))
    pid = "0" * 32
    root = project_dir(pid)
    write_project(
        root,
        (1.1, np.radians(90), np.array([3.0, -2.0])),
        [[1.0, 2.0], [2.0, 2.0]],
        [2.5, 3.4],
        0,
    )
    plan = json.loads((root / "scene" / "scene.json").read_text())
    (root / "scene" / "scene.json").write_text(
        json.dumps(plan | {"capture": None})
    )  # not registered yet
    vggt_recon.write_ply(
        root / "recon" / "points.ply", np.zeros((10, 3)), np.zeros((10, 3), np.uint8)
    )
    fitted = random_splat()
    monkeypatch.setattr(
        sp,
        "load_views",
        lambda root, max_side: (
            [np.zeros((16, 16, 3), np.uint8)],
            np.eye(4)[None],
            np.eye(3)[None],
        ),
    )
    monkeypatch.setattr(sp, "train", lambda *a, **k: fitted)

    assert STAGES["splat"](pid, {})["splat"].startswith(
        "recon/splat.ply"
    )  # not registered yet
    assert not (root / "scene" / "splat.ply").exists()
    STAGES["register"](pid, {})  # places it
    t = json.loads((root / "scene" / "scene.json").read_text())["capture"][
        "T_video_to_plan"
    ]
    placed = sp.read_splat(root / "scene" / "splat.ply")
    expected = sp.bake(fitted, sp.viewer_matrix(t))
    assert all(np.allclose(placed[f], expected[f], atol=1e-4) for f in sp.FIELDS)
    assert STAGES["splat"](pid, {})["splat"] == "scene/splat.ply"
    eye = json.loads((root / "scene" / "splat.json").read_text())["camera_height"]
    assert eye == pytest.approx(1.5, abs=0.05)  # write_project films at 1.5 m
    start = json.loads((root / "scene" / "splat.json").read_text())["start"]
    assert start == pytest.approx(
        [2.0, 1.5, 2.0], abs=0.05
    )  # the middle keyframe, plan (2, 2) at 1.5 m
