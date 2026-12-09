"""glTF export: re-open the .glb and check hierarchy names, materials, UV2, lights and cameras;
a headless Blender import if Blender is installed."""

import io
import json
import shutil
import struct
import subprocess
import uuid
from pathlib import Path

import numpy as np
import pytest
import trimesh
from PIL import Image

from scaenographia.design.ops import AddLight, AddMaterial, SetMaterial
from scaenographia.design.variants import OP, SavedView, resolve
from scaenographia.export.gltf import to_glb
from scaenographia.scene import Scene
from scaenographia.scene.models import Light, Material, MaterialMaps, RoomAnchor

FIXTURE = Path(__file__).parent / "fixtures" / "simple_apartment.json"
SCRIPT = Path(__file__).parents[1] / "src/scaenographia/export/blender_setup.py"
VIEWS = [SavedView(name="Living", eye=(2, 2, 1.6), target=(4, 3, 1.2)),
         SavedView(name="Top", eye=(5, 3.5, 12), target=(5, 3.5, 0))]  # fmt: skip


def _json(glb: bytes) -> dict:
    n = struct.unpack_from("<I", glb, 12)[0]
    return json.loads(glb[20 : 20 + n])


@pytest.fixture
def glb(tmp_path) -> bytes:
    base = Scene.model_validate_json(FIXTURE.read_text())
    for name, mode in (("base.png", "RGB"), ("rough.png", "L")):
        Image.new(mode, (8, 8), 128).save(tmp_path / name)
    tex = Material(id="oak-tex", name="Oak", kind="pbr", base_color="#a07850", uv_scale_m=0.5, licence="CC0", source="test",
                   maps=MaterialMaps(base_color=str(tmp_path / "base.png"), roughness=str(tmp_path / "rough.png")))  # fmt: skip
    builtin = {"op": "add_builtin", "run": {"id": "k1", "family": "kitchen", "room_id": "kitchen", "wall_id": "e3",
               "side": "left", "start_m": 4.2, "length_m": 2.4, "modules": [], "upper": True}}  # fmt: skip
    ops = [
        AddMaterial(material=tex),
        SetMaterial(surface="floor:living", material_id="oak-tex"),
        AddLight(light=Light(id="d1", kind="downlight", anchor=RoomAnchor(room_id="living", u=0.5, v=0.5))),
        AddLight(light=Light(id="pend1", kind="pendant", anchor=RoomAnchor(room_id="kitchen", u=0.5, v=0.5))),
        OP.validate_python(builtin),
    ]  # fmt: skip
    return to_glb(resolve(base, ops), VIEWS)


def test_hierarchy_and_stable_names(glb):
    doc = _json(glb)
    nodes = doc["nodes"]
    names = [n["name"] for n in nodes]
    assert len(names) == len(set(names))
    house = nodes[doc["scenes"][0]["nodes"][0]]
    assert house["name"] == "House"
    children = {nodes[i]["name"] for i in house["children"]}
    assert {"Room living", "Room kitchen", "camera.Living", "camera.Top"} <= children
    living = next(n for n in nodes if n["name"] == "Room living")
    parts = [nodes[i]["name"] for i in living["children"]]
    assert parts == [
        "living.Walls",
        "living.Floor",
        "living.Ceiling",
        "living.Objects",
        "living.Lights",
    ]
    under = {nodes[c]["name"] for n in nodes if n["name"].endswith((".Walls", ".Objects", ".Lights"))
             for c in n.get("children", [])}  # fmt: skip
    assert {"wall.e1", "object.sofa", "builtin.k1", "light.d1", "light.pend1"} <= under


def test_materials_uvs_and_lightmap_uv2(glb):
    doc = _json(glb)
    mats = {m["name"]: m for m in doc["materials"]}
    assert len(doc["materials"]) == 12
    oak = mats["oak-tex"]["pbrMetallicRoughness"]
    assert {"baseColorTexture", "metallicRoughnessTexture"} <= oak.keys()
    assert len(doc["images"]) == 2 and all(
        i["mimeType"] == "image/png" for i in doc["images"]
    )
    meshes = {m["name"]: m for m in doc["meshes"]}
    for name in ("wall.e1", "living.Floor", "living.Ceiling", "builtin.k1"):
        assert all(
            "TEXCOORD_1" in p["attributes"] for p in meshes[name]["primitives"]
        ), name
    assert all(
        "TEXCOORD_1" not in p["attributes"] for p in meshes["object.sofa"]["primitives"]
    )

    scene = trimesh.load(io.BytesIO(glb), file_type="glb")
    floor = scene.geometry["living.Floor"]
    assert (floor.face_normals[:, 1] > 0.99).all()  # floors face up, ceilings down
    assert (scene.geometry["living.Ceiling"].face_normals[:, 1] < -0.99).all()
    uv = np.asarray(floor.visual.uv)
    width = floor.bounds[1][0] - floor.bounds[0][0]
    assert np.ptp(uv[:, 0]) == pytest.approx(
        width / 0.5, rel=1e-3
    )  # metres / uv_scale_m
    assert scene.bounds[1][1] == pytest.approx(2.7, abs=1e-3)  # y up, wall height


def test_lights_and_cameras(glb):
    doc = _json(glb)
    assert "KHR_lights_punctual" in doc["extensionsUsed"]
    lights = doc["extensions"]["KHR_lights_punctual"]["lights"]
    assert sorted(x["type"] for x in lights) == ["point", "spot"]
    assert all(x["intensity"] > 0 for x in lights)
    cams = {n["name"]: n for n in doc["nodes"] if "camera" in n}
    assert set(cams) == {"camera.Living", "camera.Top"}
    # the top view looks straight down -y from 12 m
    top = cams["camera.Top"]
    assert top["translation"] == pytest.approx([5, 12, 3.5])
    q = top["rotation"]
    m = trimesh.transformations.quaternion_matrix([q[3], *q[:3]])
    assert m[:3, :3] @ [0, 0, -1] == pytest.approx([0, -1, 0], abs=1e-6)


@pytest.mark.skipif(shutil.which("blender") is None, reason="blender not installed")
def test_blender_imports_it_headless(glb, tmp_path):
    path = tmp_path / "house.glb"
    path.write_bytes(glb)
    out = subprocess.run(
        ["blender", "--background", "--factory-startup", "--python", str(SCRIPT), "--",
         str(path), "--save", str(tmp_path / "house.blend")],
        check=False, capture_output=True, text=True, timeout=300,
    )  # fmt: skip
    assert out.returncode == 0, out.stderr[-2000:]
    assert "6 room collections, 2 cameras" in out.stdout
    assert (tmp_path / "house.blend").exists()


def test_api_exports_the_variant(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from scaenographia import variant_store
    from scaenographia.api.main import app
    from scaenographia.storage import project_dir

    monkeypatch.setenv("SCAENOGRAPHIA_DATA", str(tmp_path))
    pid = uuid.uuid4().hex
    project_dir(pid).mkdir()
    (project_dir(pid) / "project.json").write_text(json.dumps({"name": "Flat"}))
    variant_store.save_base(pid, Scene.model_validate_json(FIXTURE.read_text()))
    v = variant_store.create(pid, "Option A", 1)
    res = TestClient(app).get(f"/projects/{pid}/variants/{v.id}/export.glb")
    assert res.status_code == 200 and res.content[:4] == b"glTF"
    assert (project_dir(pid) / "exports" / f"{v.id}.glb").read_bytes() == res.content
