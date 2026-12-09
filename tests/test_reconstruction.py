import json

import numpy as np
import pytest
from PIL import Image

from scaenographia.reconstruction import vggt_recon as vr
from scaenographia.storage import project_dir
from scaenographia.worker.stages import STAGES


def random_similarity(rng):
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    r = q * np.sign(np.linalg.det(q))  # proper rotation
    return float(rng.uniform(0.5, 2.0)), r, rng.normal(size=3)


def test_chunk_ranges_cover_every_frame_with_the_overlap():
    assert vr.chunk_ranges(10, 4, 1) == [(0, 4), (3, 7), (6, 10)]
    assert vr.chunk_ranges(5, 64, 8) == [(0, 5)]
    assert vr.chunk_ranges(11, 10, 8) == [(0, 10), (2, 11)]
    with pytest.raises(ValueError):
        vr.chunk_ranges(10, 8, 8)


def test_umeyama_recovers_a_similarity():
    rng = np.random.default_rng(0)
    s, r, t = random_similarity(rng)
    src = rng.normal(size=(200, 3))
    s2, r2, t2 = vr.umeyama(src, src @ (s * r).T + t)
    assert s2 == pytest.approx(s) and np.allclose(r2, r) and np.allclose(t2, t)


def test_apply_similarity_keeps_points_in_front_of_the_same_cameras():
    rng = np.random.default_rng(1)
    s, r, t = random_similarity(rng)
    _, rc, tc = random_similarity(rng)
    ext = np.concatenate([rc, tc[:, None]], 1)[None]
    x = rng.normal(size=(5, 3))
    x2, ext2 = vr.apply_similarity(s, r, t, x, ext)
    cam = x @ rc.T + tc
    cam2 = x2 @ ext2[0, :, :3].T + ext2[0, :, 3]
    assert np.allclose(cam2, s * cam)  # same camera directions, global scale


def test_reconstruct_stitches_chunks_into_the_first_chunks_frame():
    rng = np.random.default_rng(2)
    n, hw = 11, (4, 5)
    gt_points = rng.normal(size=(n, *hw, 3))
    gt_ext = []
    for _ in range(n):
        _, r, t = random_similarity(rng)
        gt_ext.append(np.concatenate([r, t[:, None]], 1))
    gt_ext = np.array(gt_ext)
    paths = list(range(n))  # the fake model only needs indices
    calls = []

    def fake_run(
        chunk,
    ):  # every chunk after the first comes back in its own random frame
        i0, i1 = chunk[0], chunk[-1] + 1
        s, r, t = random_similarity(rng) if calls else (1.0, np.eye(3), np.zeros(3))
        calls.append(chunk)
        pts, ext = vr.apply_similarity(s, r, t, gt_points[i0:i1], gt_ext[i0:i1])
        return {
            "points": pts, "extrinsics": ext, "intrinsics": np.zeros((i1 - i0, 3, 3)),
            "conf": rng.uniform(1, 2, size=(i1 - i0, *hw)), "colors": np.zeros((i1 - i0, *hw, 3)),
        }  # fmt: skip

    out = vr.reconstruct(paths, fake_run, chunk_size=5, overlap=2)
    assert calls == [[0, 1, 2, 3, 4], [3, 4, 5, 6, 7], [6, 7, 8, 9, 10]]
    assert out["points"].shape == gt_points.shape
    assert np.allclose(out["points"], gt_points) and np.allclose(
        out["extrinsics"], gt_ext
    )


@pytest.mark.parametrize(
    ("w", "h", "model_hw"), [(1920, 1080, (294, 518)), (1080, 1920, (518, 518))]
)
def test_intrinsics_map_back_to_the_original_frame(w, h, model_hw):
    assert vr.model_hw(w, h) == model_hw
    mh, mw = model_hw
    k = np.array([[400.0, 0, mw / 2], [0, 400.0, mh / 2], [0, 0, 1]])
    k2 = vr.to_image_intrinsics(k, w, h)
    assert k2[0, 2] == pytest.approx(w / 2) and k2[1, 2] == pytest.approx(h / 2, abs=2)
    assert k2[0, 0] == pytest.approx(400 * w / 518)


def test_write_ply_round_trips(tmp_path):
    xyz = np.array([[1, 2, 3], [-1, 0.5, 2]], np.float32)
    rgb = np.array([[255, 0, 10], [1, 2, 3]], np.uint8)
    vr.write_ply(tmp_path / "p.ply", xyz, rgb)
    raw = (tmp_path / "p.ply").read_bytes()
    header, body = raw.split(b"end_header\n")
    assert b"element vertex 2" in header
    v = np.frombuffer(body, dtype=[("xyz", "<f4", 3), ("rgb", "u1", 3)])
    assert np.array_equal(v["xyz"], xyz) and np.array_equal(v["rgb"], rgb)


def test_quaternions_are_colmap_order():
    rz90 = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
    q = vr.quat_wxyz(np.stack([np.eye(3), rz90]))
    assert np.allclose(np.abs(q[0]), [1, 0, 0, 0])
    assert np.allclose(np.abs(q[1]), [np.sqrt(0.5), 0, 0, np.sqrt(0.5)])


def test_reconstruct_stage_writes_poses_and_cloud(tmp_path, monkeypatch):
    monkeypatch.setenv("SCAENOGRAPHIA_DATA", str(tmp_path))
    pid = "0" * 32
    frames = project_dir(pid) / "frames"
    frames.mkdir(parents=True)
    names = [f"{i:06d}.jpg" for i in range(1, 4)]
    for n in names:
        Image.new("RGB", (640, 360)).save(frames / n)
    (frames / "index.json").write_text(
        json.dumps({"frames": [{"file": n, "t": i / 2} for i, n in enumerate(names)]})
    )

    def fake_chunk(model, paths):
        s, hw = len(paths), (2, 3)
        ext = np.tile(np.concatenate([np.eye(3), np.zeros((3, 1))], 1), (s, 1, 1))
        k = np.tile(np.array([[300.0, 0, 259], [0, 300, 147], [0, 0, 1]]), (s, 1, 1))
        return {
            "extrinsics": ext, "intrinsics": k, "points": np.ones((s, *hw, 3)),
            "conf": np.arange(s * 6, dtype=float).reshape(s, *hw) + 1,
            "colors": np.zeros((s, *hw, 3), np.uint8),
        }  # fmt: skip

    monkeypatch.setattr(vr, "load_model", lambda: "model")
    monkeypatch.setattr(vr, "run_chunk", fake_chunk)
    result = STAGES["reconstruct"](pid, {})
    assert (
        result["frames"] == 3 and result["points"] == 9
    )  # above the median confidence
    poses = json.loads((project_dir(pid) / "recon" / "poses.json").read_text())
    assert [i["name"] for i in poses["images"]] == names
    assert poses["cameras"][0]["width"] == 640 and poses["images"][0]["qvec"][
        0
    ] == pytest.approx(1)
    assert (project_dir(pid) / "recon" / "points.ply").read_bytes().startswith(b"ply\n")


def test_reconstruct_stage_needs_keyframes(tmp_path, monkeypatch):
    monkeypatch.setenv("SCAENOGRAPHIA_DATA", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="run extract_frames first"):
        STAGES["reconstruct"]("0" * 32, {})


def test_fit_focal_recovers_the_pinhole_that_made_the_pointmap():
    from scaenographia.reconstruction import mast3r_slam as ms

    h, w, f = 24, 32, 41.0
    v, u = np.mgrid[0:h, 0:w]
    z = np.random.default_rng(0).uniform(1, 5, (h, w))
    pts = np.stack([(u + 0.5 - w / 2) * z / f, (v + 0.5 - h / 2) * z / f, z], -1)
    assert ms.fit_focal(
        pts.reshape(-1, 3), np.arange(h * w, dtype=float), h, w
    ) == pytest.approx(f)


def test_se3_camera_to_world_becomes_colmap_world_to_camera():
    from scipy.spatial.transform import Rotation

    from scaenographia.reconstruction import mast3r_slam as ms

    rot = Rotation.from_euler("xyz", [10, -40, 25], degrees=True)
    centre = np.array([1.0, -2.0, 0.5])
    ext = ms.world_to_camera(
        np.concatenate([centre, rot.as_quat()])
    )  # quat: x, y, z, w
    assert ext[:, :3] @ rot.as_matrix() == pytest.approx(np.eye(3))  # R_cw = R_wc^T
    assert ext[:, :3] @ centre + ext[:, 3] == pytest.approx(
        np.zeros(3)
    )  # centre -> origin


def _frames(pid: str, n: int) -> list[str]:
    frames = project_dir(pid) / "frames"
    frames.mkdir(parents=True)
    names = [f"{i:06d}.jpg" for i in range(1, n + 1)]
    for name in names:
        Image.new("RGB", (640, 360)).save(frames / name)
    (frames / "index.json").write_text(
        json.dumps({"frames": [{"file": x, "t": i / 10} for i, x in enumerate(names)]})
    )
    return names


def test_long_walkthroughs_go_to_mast3r_slam_keyframes_only(tmp_path, monkeypatch):
    from scaenographia.reconstruction import mast3r_slam as ms

    monkeypatch.setenv("SCAENOGRAPHIA_DATA", str(tmp_path))
    pid = "1" * 32
    names = _frames(pid, 6)
    k = np.array([[500.0, 0, 320], [0, 500, 180], [0, 0, 1]])

    def fake_run(paths, model, progress):
        assert len(paths) == 6 and model == "mast3r"
        return {
            "keyframes": [0, 2, 5], "extrinsics": np.tile(np.eye(4)[:3], (3, 1, 1)),
            "intrinsics": np.tile(k, (3, 1, 1)), "points": np.ones((5, 3)),
            "colors": np.zeros((5, 3), np.uint8),
            "stats": {"keyframes": 3, "relocalisations": 1, "lost_frames": 0},
        }  # fmt: skip

    monkeypatch.setattr(ms, "load_model", lambda: "mast3r")
    monkeypatch.setattr(ms, "run", fake_run)
    monkeypatch.setattr(vr, "load_model", lambda: pytest.fail("VGGT should not load"))
    result = STAGES["reconstruct"](
        pid, {"chunk_size": 4, "overlap": 1}
    )  # 6 frames > one chunk
    assert (result["method"], result["frames"], result["points"]) == (
        "mast3r_slam",
        3,
        5,
    )
    assert {"seconds", "peak_vram_gib"} <= result.keys()
    poses = json.loads((project_dir(pid) / "recon" / "poses.json").read_text())
    assert [i["name"] for i in poses["images"]] == [names[0], names[2], names[5]]
    assert poses["cameras"][0]["params"] == [
        500,
        500,
        320,
        180,
    ]  # already at image resolution
    assert (poses["method"], poses["relocalisations"], poses["frames_in"]) == (
        "mast3r_slam",
        1,
        6,
    )
    with pytest.raises(ValueError, match="unknown method"):
        STAGES["reconstruct"](pid, {"method": "colmap"})


def test_slam_refuses_frames_with_gaps_and_auto_falls_back_to_vggt(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("SCAENOGRAPHIA_DATA", str(tmp_path))
    pid = "2" * 32
    _frames(pid, 6)
    index = project_dir(pid) / "frames" / "index.json"
    entries = json.loads(index.read_text())["frames"]
    entries[3]["t"] = 5.0  # a dropped blur run
    index.write_text(json.dumps({"frames": entries}))
    with pytest.raises(ValueError, match="continuous stream"):
        STAGES["reconstruct"](pid, {"method": "mast3r_slam"})

    class ReachedVGGT(Exception):
        pass

    def vggt(*_):
        raise ReachedVGGT

    monkeypatch.setattr(vr, "load_model", lambda: "vggt")
    monkeypatch.setattr(vr, "reconstruct", vggt)
    with pytest.raises(ReachedVGGT):  # 6 frames > one chunk, but gappy: not SLAM
        STAGES["reconstruct"](pid, {"chunk_size": 4, "overlap": 1})
