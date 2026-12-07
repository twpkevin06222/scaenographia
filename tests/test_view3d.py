"""What the 3D view loads: wall meshes as GLB by key, rooms' walls, and saved views."""

import io
import json
from pathlib import Path

import fakeredis
import numpy as np
import pytest
import trimesh
from fastapi.testclient import TestClient

from scaenographia.api.main import app, get_redis
from scaenographia.geometry import meshes

FIXTURE = Path(__file__).parent / "fixtures" / "simple_apartment.json"


@pytest.fixture
def variant(tmp_path, monkeypatch):
    monkeypatch.setenv("SCAENOGRAPHIA_DATA", str(tmp_path))
    app.dependency_overrides[get_redis] = fakeredis.FakeRedis
    c = TestClient(app)
    pid = c.post("/projects", json={"name": "flat"}).json()["id"]
    c.post(f"/projects/{pid}/bases", json=json.loads(FIXTURE.read_text()))
    vid = c.post(f"/projects/{pid}/variants", json={"name": "A"}).json()["id"]
    yield c, f"/projects/{pid}/variants/{vid}"
    app.dependency_overrides.clear()


def test_resolved_scene_sends_mesh_keys_not_vertices(variant):
    c, url = variant
    r = c.get(f"{url}/resolved").json()
    assert all(set(m) == {"wall_id", "key"} for m in r["meshes"])
    living = next(x for x in r["rooms"] if x["id"] == "living")
    assert set(living["wall_ids"]) == {"e1", "e4", "s1", "p3"}


def test_wall_glb_is_y_up_and_keyed_by_the_wall(variant):
    c, url = variant
    before = {m["wall_id"]: m["key"] for m in c.get(f"{url}/resolved").json()["meshes"]}
    res = c.get(f"{url}/walls/{before['e1']}.glb")
    assert res.status_code == 200 and "immutable" in res.headers["cache-control"]
    glb = trimesh.load(io.BytesIO(res.content), file_type="glb", force="mesh")
    (x0, y0, z0), (x1, y1, z1) = glb.bounds
    t = next(
        w["thickness"]
        for w in json.loads(FIXTURE.read_text())["walls"]
        if w["id"] == "e1"
    )
    # 10 m long plus the corner joins, 2.7 m up, its thickness along plan y
    assert (x1 - x0, y1 - y0, z1 - z0) == pytest.approx((10 + t, 2.7, t), abs=1e-6)
    # Outward normals survive the axis swap: the mesh is closed with positive volume.
    assert glb.volume > 0

    # Moving p3 changes p3 (and walls it meets), never a wall it doesn't touch.
    after = c.post(
        f"{url}/ops",
        json=[{"op": "move_wall", "wall_id": "p3", "a": [0, 3.5], "b": [6, 3.5]}],
    )
    keys = {m["wall_id"]: m["key"] for m in after.json()["meshes"]}
    assert keys["p3"] != before["p3"] and keys["e2"] == before["e2"]

    meshes._cache.clear()  # a restarted server rebuilds the mesh from the variant
    assert c.get(f"{url}/walls/{keys['p3']}.glb").status_code == 200
    assert c.get(f"{url}/walls/{'0' * 64}.glb").status_code == 404


def test_saved_views_live_on_the_variant(variant):
    c, url = variant
    view = {
        "name": "Living from the hall",
        "eye": [8, 6, 1.6],
        "target": [3, 2, 1.2],
        "fov_deg": 60,
    }
    v = c.put(f"{url}/views", json=[view]).json()
    assert v["views"] == [view]
    c.post(f"{url}/ops", json=[{"op": "set_north", "deg": 10}])  # ops keep the header
    assert c.get(url).json()["views"] == [view]
    copy = c.post(f"{url}/duplicate", json={}).json()
    assert copy["views"] == [view]
    assert c.put(f"{url}/views", json=[view, view]).status_code == 422
    assert c.put(f"{url}/views", json=[{**view, "fov_deg": 0}]).status_code == 422
    assert c.put(f"{url}/views", json=[]).json()["views"] == []


def test_glb_winding_matches_the_plan_mesh():
    """The y/z swap mirrors the mesh; faces are reversed so normals still point outwards."""
    from shapely import Polygon

    from scaenographia.scene.models import Wall

    wall = Wall(id="w", a=(0, 0), b=(2, 0), thickness=0.2, height=2.5, kind="partition")
    m = meshes.wall_mesh(wall, Polygon([(0, -0.1), (2, -0.1), (2, 0.1), (0, 0.1)]), [])
    glb = trimesh.load(io.BytesIO(meshes.to_glb(m)), file_type="glb", force="mesh")
    top = glb.face_normals[glb.triangles_center[:, 1] > 2.49]
    assert np.allclose(top, [0, 1, 0])  # the top faces look up (+y)
