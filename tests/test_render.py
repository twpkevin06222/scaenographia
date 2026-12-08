"""Concept renders with the diffusion backend mocked: passes and masks, prompt building, the
vLLM sleep/run/wake order, and the metadata each image is saved with."""

import io
import json
import random
import uuid
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from scaenographia import variant_store
from scaenographia.design.ops import SetRoomType
from scaenographia.design.variants import resolve
from scaenographia.render import diffusion
from scaenographia.render.passes import (
    PassError,
    RenderCamera,
    load_passes,
    mask,
    save_passes,
)
from scaenographia.render.prompting import build_prompt, for_backend
from scaenographia.scene import Scene
from scaenographia.storage import project_dir
from scaenographia.worker import models
from scaenographia.worker.tasks import run_stage

FIXTURE = Path(__file__).parent / "fixtures" / "simple_apartment.json"
W, H = 1024, 512
LEGEND = {1: "floor:living", 2: "object:sofa:body", 3: "wall:e1:a"}


@pytest.fixture
def base() -> Scene:
    return Scene.model_validate_json(FIXTURE.read_text())


@pytest.fixture
def project(tmp_path, monkeypatch, base) -> tuple[str, str]:
    """A project with the fixture as base and one variant; returns (project id, variant id)."""
    monkeypatch.setenv("SCAENOGRAPHIA_DATA", str(tmp_path))
    pid = uuid.uuid4().hex
    project_dir(pid).mkdir()
    variant_store.save_base(pid, base)
    return pid, variant_store.create(pid, "Option A", 1).id


def _png(a: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(a.astype(np.uint8)).save(buf, "PNG")
    return buf.getvalue()


def _passes(root: Path, variant_id: str, r, w: int = W, h: int = H) -> str:
    """Floor on the left half, the sofa on the right half, a wall strip along the top."""
    ids = np.zeros((h, w, 3), np.uint8)
    ids[:, : w // 2, 0] = 1
    ids[:, w // 2 :, 0] = 2
    ids[:8, :, 0] = 3
    normals = np.full((h, w, 3), [128, 255, 128])  # up
    normals[:, w // 2 :] = [128, 128, 255]  # facing the camera
    depth = np.full((h, w), 4.0, np.float32)
    depth[:, w // 2 :] = 2.5
    depth[h - 4 :, :4] = 0  # background
    rid = uuid.uuid4().hex
    cam = RenderCamera(eye=(1, 1, 1.5), target=(3, 3, 1), fov_deg=50, width=w, height=h)
    save_passes(
        root, rid, variant_id, r, cam, LEGEND, "Sofa view", _png(np.full((h, w, 3), 200)),
        _png(normals), _png(ids), depth.astype("<f4").tobytes(),
    )  # fmt: skip
    return rid


def test_passes_store_depth_edges_legend_and_masks(project, base):
    pid, vid = project
    root = project_dir(pid)
    r = resolve(base, [])
    rid = _passes(root, vid, r)
    p = load_passes(root, rid)
    assert (p.camera.near, p.camera.far) == (2.5, 4.0)
    assert p.room_id == "living"  # floor and sofa both stand in it
    sofa = next(e for e in p.legend if e.id == 2)
    assert (sofa.object_id, sofa.category, sofa.room_id) == ("sofa", "sofa", "living")
    assert next(e for e in p.legend if e.id == 1).role == "floor"

    folder = root / "renders" / rid
    depth = np.asarray(Image.open(folder / "depth.png"))
    assert depth.dtype == np.uint16
    assert (
        depth[100, 10] == 65535 and depth[100, W - 10] == 0 and depth[H - 1, 0] == 65535
    )
    control = np.asarray(Image.open(folder / "depth_control.png"))
    assert (
        control[100, W - 10] == 255 and control[H - 1, 0] == 0
    )  # near white, background black
    e = np.asarray(Image.open(folder / "edges.png")) > 0
    assert e[100, W // 2] and not e[100, 10] and e[8, 100]

    floor = mask(root, rid, role="floor")
    assert floor[100, 10] and not floor[100, W - 10] and not floor[2, 10]
    assert mask(root, rid, category="sofa")[100, W - 10]
    assert mask(root, rid, object_id="sofa").sum() == (H - 8) * W // 2
    assert mask(root, rid, room="living", role="floor").sum() == floor.sum()
    assert not mask(root, rid, room="kitchen").any()


def test_passes_refuse_bad_sizes_and_unknown_ids(project, base):
    pid, vid = project
    r = resolve(base, [])
    with pytest.raises(PassError, match="multiples of 16"):
        _passes(project_dir(pid), vid, r, w=1000, h=512)
    with pytest.raises(PassError, match="long side"):
        _passes(project_dir(pid), vid, r, w=512, h=256)
    LEGEND.pop(3)
    try:
        with pytest.raises(PassError, match=r"ids \[3\]"):
            _passes(project_dir(pid), vid, r)
    finally:
        LEGEND[3] = "wall:e1:a"


def test_prompt_is_deterministic_and_complete(base):
    r = resolve(base, [SetRoomType(room_id="living", type="living")])
    a = build_prompt(r, "living", "golden_hour", "  a  reading corner ")
    shuffled = list(r.surfaces.items())
    random.Random(1).shuffle(shuffled)
    b = build_prompt(
        r.model_copy(update={"surfaces": dict(shuffled)}),
        "living",
        "golden_hour",
        "a reading corner",
    )
    assert a == b
    oak = r.materials["wood-oak"].name
    assert a.startswith("Photorealistic interior design photograph of a living room.")
    assert f"floor: {oak}" in a and "Furniture: sofa" in a
    assert (
        "golden-hour" in a and "a reading corner." in a and "Keep the exact camera" in a
    )
    assert build_prompt(r, "living", None) != build_prompt(r, "living", "evening")

    qwen = for_backend(a, "qwen_edit", "edges", True)
    assert qwen.startswith("Picture 1") and "edge map" in qwen and "picture 3" in qwen
    assert for_backend(a, "qwen_controlnet", "", False) == a


def _fake_backend(calls: list[str], fail: bool = False):
    def run(job, job_path):
        calls.append("run")
        if fail:
            raise diffusion.RenderError("out of memory")
        Image.new("RGB", (job["width"], job["height"])).save(job["out"])
        return {"load_s": 1.0, "run_s": 2.0, "peak_vram_mb": 1234}

    return run


def test_stage_sleeps_vllm_runs_and_always_wakes(project, base, monkeypatch):
    pid, vid = project
    rid = _passes(project_dir(pid), vid, resolve(base, []))
    calls: list[str] = []
    monkeypatch.setattr(models, "_llm_post", lambda path: calls.append(path) or True)
    monkeypatch.setattr(diffusion, "run_backend", _fake_backend(calls))
    run_stage("render_concept", pid, {"render_id": rid})
    assert calls == ["/sleep?level=1", "run", "/wake_up"]

    calls.clear()
    monkeypatch.setattr(diffusion, "run_backend", _fake_backend(calls, fail=True))
    with pytest.raises(diffusion.RenderError):
        run_stage("render_concept", pid, {"render_id": rid})
    assert calls == ["/sleep?level=1", "run", "/wake_up"]


def test_outputs_carry_metadata_seed_and_style_lock(project, base, monkeypatch):
    pid, vid = project
    root = project_dir(pid)
    r = resolve(base, [])
    rid = _passes(root, vid, r)
    jobs: list[dict] = []
    fake = _fake_backend([])
    monkeypatch.setattr(
        diffusion,
        "run_backend",
        lambda job, path: (jobs.append(job), fake(job, path))[1],
    )

    first = diffusion.generate(
        root, r, {"render_id": rid, "backend": "qwen_controlnet", "lighting": "evening",
                  "strengths": {"depth": 0.5}, "extra_text": "linen sofa"},
    )  # fmt: skip
    saved = json.loads((root / first.image).with_suffix(".json").read_text())
    assert saved["variant_id"] == vid and saved["backend"] == "qwen_controlnet"
    assert saved["model"] == "Qwen/Qwen-Image + InstantX/Qwen-Image-ControlNet-Union"
    assert (
        saved["seed"] == diffusion.variant_seed(vid) and saved["lighting"] == "evening"
    )
    assert saved["strengths"] == {
        "steps": 30,
        "true_cfg_scale": 4.0,
        "depth": 0.5,
        "canny": 0.6,
        "control_end": 0.9,
    }
    assert saved["prompt"] == jobs[0]["prompt"] and "linen sofa" in saved["prompt"]
    assert saved["report"]["peak_vram_mb"] == 1234 and saved["approved"] is False
    with pytest.raises(ValueError, match="takes"):
        diffusion.generate(
            root,
            r,
            {"render_id": rid, "backend": "qwen_edit", "strengths": {"depth": 1}},
        )

    # No approved image yet: style lock adds nothing. Approve the first, then it is the reference.
    unlocked = diffusion.generate(root, r, {"render_id": rid, "style_lock": True})
    assert unlocked.style_lock is None and jobs[-1]["reference"] is None
    path = root / first.image
    path.with_suffix(".json").write_text(
        first.model_copy(update={"approved": True}).model_dump_json()
    )
    rid2 = _passes(root, vid, r)  # another view of the same room
    locked = diffusion.generate(root, r, {"render_id": rid2, "style_lock": True})
    assert locked.style_lock == first.image and jobs[-1]["reference"] == str(path)
    assert locked.seed == first.seed  # fixed per variant
    assert (
        jobs[-1]["prompt"].startswith("Picture 1") and "picture 3" in jobs[-1]["prompt"]
    )
    assert [o.id for o in (unlocked, locked)] == ["2", "1"]  # numbered per render

    with pytest.raises(ValueError, match="not an image in this project"):
        diffusion.generate(root, r, {"render_id": rid, "reference": "../../etc/passwd"})
    with pytest.raises(KeyError):
        diffusion.generate(root, r, {"render_id": "../x"})
