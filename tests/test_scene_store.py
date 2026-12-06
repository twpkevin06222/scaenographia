import json
import subprocess
import sys
import uuid
from pathlib import Path

from fastapi.testclient import TestClient

from scaenographia import scene_store
from scaenographia.scene.legacy import Scene
from scaenographia.storage import project_dir

FIXTURE = Path(__file__).parent / "fixtures" / "legacy_apartment.json"
PLAN = Scene.model_validate_json(FIXTURE.read_text())


def new_project() -> str:
    pid = (
        uuid.uuid4().hex
    )  # unique, so tests sharing one Postgres database never collide
    (project_dir(pid) / "scene").mkdir(parents=True)
    return pid


def test_every_save_is_a_new_version(backend):
    pid = new_project()
    assert scene_store.load_scene(pid) == Scene() and scene_store.history(pid) == []
    edited = PLAN.model_copy(update={"objects": []})
    assert scene_store.save_scene(pid, PLAN, "vectorize_floorplan") == 1
    assert scene_store.save_scene(pid, edited, "prompt", "remove everything") == 2

    assert scene_store.load_scene(pid) == edited
    assert scene_store.scene_at(pid, 1) == PLAN and scene_store.scene_at(pid, 3) is None
    assert [
        (h["version"], h["source"], h["note"]) for h in scene_store.history(pid)
    ] == [
        (1, "vectorize_floorplan", None),
        (2, "prompt", "remove everything"),
    ]
    export = project_dir(pid) / "scene" / "scene.json"
    assert (
        Scene.model_validate_json(export.read_text()) == edited
    )  # file copy of the latest


def test_a_scene_saved_before_the_store_is_imported_once(backend):
    pid = new_project()
    (project_dir(pid) / "scene" / "scene.json").write_text(PLAN.model_dump_json())
    assert scene_store.load_scene(pid) == PLAN
    scene_store.load_scene(pid)
    assert [h["source"] for h in scene_store.history(pid)] == ["import"]


def test_duckdb_waits_for_another_process_holding_the_file(tmp_path, monkeypatch):
    monkeypatch.setenv("SCAENOGRAPHIA_DATA", str(tmp_path))
    pid = new_project()
    scene_store.save_scene(pid, PLAN, "editor")
    holder = subprocess.Popen(
        [sys.executable, "-c", ("import duckdb, sys, time; c = duckdb.connect(sys.argv[1]); "
         "print('open', flush=True); time.sleep(1)"), str(tmp_path / "scaenographia.duckdb")],
        stdout=subprocess.PIPE, text=True,
    )  # fmt: skip
    assert holder.stdout.readline().strip() == "open"
    assert scene_store.save_scene(pid, PLAN, "editor") == 2  # after the holder exits
    holder.wait()


def test_api_keeps_the_edit_history(backend, monkeypatch):
    from scaenographia.api import main
    from scaenographia.placement.tools import AddObject

    client = TestClient(main.app)
    pid = client.post("/projects", json={"name": "flat"}).json()["id"]
    empty = PLAN.model_copy(update={"objects": []})
    assert (
        client.put(
            f"/projects/{pid}/scene", json=json.loads(empty.model_dump_json())
        ).status_code
        == 200
    )
    monkeypatch.setattr(main, "plan_edits", lambda *a: [AddObject(
        category="sofa", room_id="living", relation="against_wall", target="n", style=None)])  # fmt: skip
    assert (
        client.post(f"/projects/{pid}/prompt", json={"prompt": "a sofa"}).status_code
        == 200
    )

    versions = client.get(f"/projects/{pid}/scene/versions").json()
    assert [(v["version"], v["source"], v["note"]) for v in versions] == [
        (1, "editor", None),
        (2, "prompt", "a sofa"),
    ]
    assert client.get(f"/projects/{pid}/scene/versions/1").json()["objects"] == []
    assert [
        o["id"] for o in client.get(f"/projects/{pid}/scene").json()["objects"]
    ] == ["sofa-1"]
    assert client.get(f"/projects/{pid}/scene/versions/9").status_code == 404

    restored = client.post(f"/projects/{pid}/scene/versions/1/restore").json()
    assert (
        restored["objects"] == []
        and client.get(f"/projects/{pid}/scene").json() == restored
    )
    assert client.get(f"/projects/{pid}/scene/versions").json()[-1] | {"created_at": None} == {
        "version": 3, "source": "restore", "note": "version 1", "created_at": None,
    }  # fmt: skip
    assert client.post(f"/projects/{pid}/scene/versions/9/restore").status_code == 404


def test_project_settings_merge_and_survive(backend):
    from scaenographia.api import main

    client = TestClient(main.app)
    pid = client.post("/projects", json={"name": "flat"}).json()["id"]
    assert client.get(f"/projects/{pid}/meta").json() == {"name": "flat"}
    client.patch(f"/projects/{pid}/meta", json={"metresPerPx": 0.0309, "jobs": ["a"]})
    r = client.patch(
        f"/projects/{pid}/meta", json={"mirrored": True, "jobs": ["b", "a"]}
    )
    assert r.json() == {
        "name": "flat",
        "metresPerPx": 0.0309,
        "mirrored": True,
        "jobs": ["b", "a"],
    }
    assert scene_store.load_meta(pid) == {
        "metresPerPx": 0.0309,
        "mirrored": True,
        "jobs": ["b", "a"],
    }
    for bad in ({"metresPerPx": 0}, {"colour": "red"}, {"jobs": "a"}):
        assert client.patch(f"/projects/{pid}/meta", json=bad).status_code == 422, bad
