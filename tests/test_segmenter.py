import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from scaenographia.ichnographia import segmenter as sg
from scaenographia.scene import Scene
from scaenographia.storage import project_dir
from scaenographia.worker.stages import STAGES

FIXTURES = Path(__file__).parent / "fixtures"
TRUTH = Scene.model_validate_json((FIXTURES / "simple_apartment.json").read_text())
MARGIN = 0.6  # scripts/render_plan.py: 60 px at 1 px = 1 cm


def cubicasa_output(scene: Scene, room_class: int = 4, px: float = 100.0):
    """What CubiCasa5k's get_polygons returns for a perfect read of `scene`: axis-aligned wall and
    opening rectangles in pixels, plus a room class map (one class everywhere)."""
    polygons, types = [], []

    def rect(w, s0, s1):
        a, b = np.array(w.a), np.array(w.b)
        d = (b - a) / w.length
        p0, p1 = a + d * s0, a + d * s1
        lo, hi = np.minimum(p0, p1), np.maximum(p0, p1)
        half = np.abs(d[::-1]) * w.thickness / 2  # across the wall
        lo, hi = (lo - half + MARGIN) * px, (hi + half + MARGIN) * px
        return np.array(
            [[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]]
        ).round()

    for w in scene.walls:
        polygons.append(rect(w, 0, w.length))
        types.append({"type": "wall", "class": sg.WALL})
    walls = {w.id: w for w in scene.walls}
    for o in scene.openings:
        polygons.append(rect(walls[o.wall_id], o.offset, o.offset + o.width))
        types.append(
            {"type": "icon", "class": sg.DOOR if o.type == "door" else sg.WINDOW}
        )
    room_map = np.full((520, 920), room_class)
    return polygons, types, room_map


def assert_matches_truth(scene: Scene, tol: float):
    """Same walls, openings and rooms as the fixture, up to the image margin and `tol` metres."""
    shift = np.array([MARGIN, MARGIN])
    assert len(scene.walls) == len(TRUTH.walls)
    for t in TRUTH.walls:
        ends = {tuple(np.array(t.a) + shift), tuple(np.array(t.b) + shift)}
        match = [
            w for w in scene.walls
            if all(min(np.linalg.norm(np.subtract(p, e)) for e in ends) < tol for p in (w.a, w.b))
        ]  # fmt: skip
        assert len(match) == 1, f"wall {t.id} not found"
        assert match[0].thickness == pytest.approx(t.thickness, abs=tol)
    for kind in ("door", "window"):
        assert sum(o.type == kind for o in scene.openings) == sum(
            o.type == kind for o in TRUTH.openings
        )

    def centre(s, o):
        w = next(w for w in s.walls if w.id == o.wall_id)
        a, b = np.array(w.a), np.array(w.b)
        return a + (b - a) / w.length * (o.offset + o.width / 2)

    for t in TRUTH.openings:
        c = centre(TRUTH, t) + shift
        found = [
            o for o in scene.openings if np.linalg.norm(centre(scene, o) - c) < 2 * tol
        ]
        assert len(found) == 1 and found[0].type == t.type, f"opening {t.id} not found"
        assert found[0].width == pytest.approx(t.width, abs=2 * tol)
    areas = sorted(_area(r.polygon) for r in scene.rooms)
    assert areas == pytest.approx(
        sorted(_area(r.polygon) for r in TRUTH.rooms), abs=1.0
    )


def _area(poly) -> float:
    x, y = np.array(poly).T
    return float(abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) / 2)


def test_to_scene_reconstructs_the_plan_from_cubicasa_polygons():
    scene = sg.to_scene(*cubicasa_output(TRUTH))
    assert_matches_truth(scene, tol=0.02)
    assert {r.label for r in scene.rooms} == {"Living Room"}  # from the room class map
    Scene.model_validate(scene.model_dump())  # a valid draft


def test_to_scene_scales_with_metres_per_px_and_drops_stray_openings():
    polygons, types, room_map = cubicasa_output(TRUTH)
    polygons.append(
        np.array([[880, 500], [900, 500], [900, 510], [880, 510]])
    )  # no wall there
    types.append({"type": "icon", "class": sg.DOOR})
    scene = sg.to_scene(polygons, types, room_map, metres_per_px=0.02, wall_height=3.0)
    assert len(scene.openings) == len(TRUTH.openings)
    assert max(w.length for w in scene.walls) == pytest.approx(2 * 5.0, abs=0.05)
    assert all(w.height == 3.0 for w in scene.walls)


@pytest.mark.parametrize("scale", [1, 3])
def test_wall_thickness_is_measured_and_normalised(scale):
    img = Image.open(FIXTURES / "simple_apartment.png")
    rgb = np.asarray(
        img.resize((img.width * scale, img.height * scale), Image.NEAREST).convert(
            "RGB"
        )
    )
    assert sg.wall_thickness_px(rgb) == pytest.approx(
        20 * scale, rel=0.1
    )  # 0.2 m at 1 px = 1 cm
    work, factor = sg.normalise_scale(rgb)
    assert sg.wall_thickness_px(work) == pytest.approx(16, abs=2)
    assert work.shape[1] * factor == pytest.approx(rgb.shape[1], abs=factor)


def test_blank_image_keeps_its_size():
    blank = np.full((100, 200, 3), 255, np.uint8)
    assert sg.wall_thickness_px(blank) is None
    assert sg.normalise_scale(blank)[1] == 1.0


def test_vectorize_stage_writes_a_valid_draft(tmp_path, monkeypatch):
    monkeypatch.setenv("SCAENOGRAPHIA_DATA", str(tmp_path))
    pid = "0" * 32
    (project_dir(pid) / "inputs").mkdir(parents=True)
    (project_dir(pid) / "scene").mkdir()
    Image.open(FIXTURES / "simple_apartment.png").save(
        project_dir(pid) / "inputs" / "floorplan.png"
    )
    monkeypatch.setattr(sg, "load_model", lambda: "model")
    monkeypatch.setattr(sg, "predict", lambda model, rgb: cubicasa_output(TRUTH))
    result = STAGES["vectorize_floorplan"](pid, {})
    assert result == {
        "walls": 7,
        "openings": 4,
        "rooms": 2,
        "scene": "scene/scene.json",
    }
    Scene.model_validate(
        json.loads((project_dir(pid) / "scene" / "scene.json").read_text())
    )


def test_vectorize_stage_reads_a_transparent_png_as_white_paper(tmp_path, monkeypatch):
    monkeypatch.setenv("SCAENOGRAPHIA_DATA", str(tmp_path))
    pid = "0" * 32
    (project_dir(pid) / "inputs").mkdir(parents=True)
    (project_dir(pid) / "scene").mkdir()
    grey = np.asarray(Image.open(FIXTURES / "simple_apartment.png").convert("L"))
    rgba = np.zeros((*grey.shape, 4), np.uint8)
    rgba[grey < 128, 3] = 255  # opaque black walls on a fully transparent background
    Image.fromarray(rgba, "RGBA").save(project_dir(pid) / "inputs" / "floorplan.png")
    seen = {}
    monkeypatch.setattr(sg, "load_model", lambda: "model")
    monkeypatch.setattr(
        sg,
        "predict",
        lambda model, rgb: (seen.setdefault("rgb", rgb), cubicasa_output(TRUTH))[1],
    )
    STAGES["vectorize_floorplan"](pid, {})
    dark = (seen["rgb"].mean(axis=2) < 128).mean()
    assert dark == pytest.approx(
        (grey < 128).mean(), abs=0.01
    )  # walls only, not the background


def test_vectorize_stage_rejects_a_non_image(tmp_path, monkeypatch):
    monkeypatch.setenv("SCAENOGRAPHIA_DATA", str(tmp_path))
    pid = "0" * 32
    (project_dir(pid) / "inputs").mkdir(parents=True)
    (project_dir(pid) / "inputs" / "floorplan.png").write_bytes(b"not an image")
    with pytest.raises(ValueError, match="not a readable image"):
        STAGES["vectorize_floorplan"](pid, {})


@pytest.mark.skipif(
    not sg.checkpoint().exists() or not __import__("torch").cuda.is_available(),
    reason="needs the CubiCasa5k weights and a GPU",
)
@pytest.mark.parametrize(
    "scale", [1, 4]
)  # 4x: walls 80 px thick, unreadable without normalising
def test_real_model_reads_the_fixture_plan(scale):
    img = Image.open(FIXTURES / "simple_apartment.png")
    rgb = np.asarray(
        img.resize((img.width * scale, img.height * scale), Image.NEAREST).convert(
            "RGB"
        )
    )
    work, factor = sg.normalise_scale(rgb)
    scene = sg.to_scene(
        *sg.predict(sg.load_model(), work), metres_per_px=0.01 / scale * factor
    )
    assert_matches_truth(
        scene, tol=0.2
    )  # wall ends inside corners: within one wall thickness (0.2 m)
