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
        json.dumps({"frames": [{"file": n} for n in names]})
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
