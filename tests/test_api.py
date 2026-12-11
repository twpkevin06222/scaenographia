import json
import shutil
import subprocess
from pathlib import Path

import fakeredis
import pytest
from fastapi.testclient import TestClient
from rq import SimpleWorker

from scaenographia.api.main import app, get_redis
from scaenographia.worker.models import ModelManager
from scaenographia.worker.progress import report

FIXTURE = Path(__file__).parent / "fixtures" / "legacy_apartment.json"


@pytest.fixture
def redis():
    return fakeredis.FakeRedis()


@pytest.fixture
def client(tmp_path, monkeypatch, redis):
    monkeypatch.setenv("SCAENOGRAPHIA_DATA", str(tmp_path))
    app.dependency_overrides[get_redis] = lambda: redis
    yield TestClient(app)
    app.dependency_overrides.clear()


@pytest.fixture
def project(client) -> str:
    r = client.post("/projects", json={"name": "flat"})
    assert r.status_code == 201
    return r.json()["id"]


def run_jobs(redis) -> None:
    SimpleWorker(["gpu"], connection=redis).work(burst=True)


def test_create_project_lays_out_dirs(client, tmp_path):
    body = client.post("/projects", json={"name": "flat"}).json()
    assert body["name"] == "flat" and body["scene"]["walls"] == []
    root = tmp_path / body["id"]
    assert {p.name for p in root.iterdir()} == {
        "inputs", "frames", "recon", "layout", "scene", "project.json",
    }  # fmt: skip


@pytest.mark.parametrize("pid", ["0" * 32, "..", "not-an-id"])
def test_unknown_or_invalid_project_is_404(client, pid):
    assert client.get(f"/projects/{pid}/scene").status_code == 404


def test_floorplan_upload(client, project, tmp_path):
    r = client.post(
        f"/projects/{project}/floorplan", files={"file": ("plan.PNG", b"png-bytes")}
    )
    assert r.status_code == 201 and r.json()["path"] == "inputs/floorplan.png"
    assert (
        tmp_path / project / "inputs" / "floorplan.png"
    ).read_bytes() == b"png-bytes"
    r = client.post(
        f"/projects/{project}/floorplan", files={"file": ("plan.exe", b"x")}
    )
    assert r.status_code == 415


def test_video_upload_streams_chunks_and_replaces(client, project, tmp_path):
    chunks = [bytes([i]) * 100_000 for i in range(30)]
    r = client.post(
        f"/projects/{project}/video?filename=walk.mp4", content=iter(chunks)
    )
    assert r.status_code == 201 and r.json()["bytes"] == 3_000_000
    inputs = tmp_path / project / "inputs"
    assert (inputs / "video.mp4").read_bytes() == b"".join(chunks)

    client.post(f"/projects/{project}/video?filename=walk.mov", content=b"again")
    assert sorted(p.name for p in inputs.iterdir()) == [
        "video.mov"
    ]  # old upload, no .part
    assert (
        client.post(
            f"/projects/{project}/video?filename=walk.txt", content=b"x"
        ).status_code
        == 415
    )


def test_scene_get_put(client, project):
    assert client.get(f"/projects/{project}/scene").json()["walls"] == []
    data = json.loads(FIXTURE.read_text())
    assert client.put(f"/projects/{project}/scene", json=data).status_code == 200
    assert client.get(f"/projects/{project}/scene").json() == data

    data["openings"][0]["offset"] = 99
    r = client.put(f"/projects/{project}/scene", json=data)
    assert r.status_code == 422 and "exceeds wall" in r.text


def test_artifacts_served_and_confined(client, project, tmp_path):
    (tmp_path / project / "recon" / "points.ply").write_bytes(b"ply")
    assert (
        client.get(f"/projects/{project}/artifacts/recon/points.ply").content == b"ply"
    )
    head = client.head(f"/projects/{project}/artifacts/recon/points.ply")
    assert (
        head.status_code == 200 and head.headers["etag"] and not head.content
    )  # cheap existence check
    (tmp_path / "secret.txt").write_text("nope")
    for path in ["../secret.txt", "..%2Fsecret.txt", "recon/missing.ply", "recon"]:
        assert client.get(f"/projects/{project}/artifacts/{path}").status_code == 404, (
            path
        )


def test_vectorize_job_writes_scene_draft(client, project, redis, monkeypatch):
    from test_segmenter import TRUTH, cubicasa_output

    from scaenographia.ichnographia import segmenter

    monkeypatch.setattr(segmenter, "load_model", lambda: "model")
    monkeypatch.setattr(segmenter, "predict", lambda model, rgb: cubicasa_output(TRUTH))
    plan = (FIXTURE.parent / "legacy_apartment.png").read_bytes()
    client.post(f"/projects/{project}/floorplan", files={"file": ("plan.png", plan)})
    job_id = client.post(f"/projects/{project}/jobs/vectorize_floorplan").json()[
        "job_id"
    ]
    assert client.get(f"/jobs/{job_id}").json()["status"] == "queued"

    run_jobs(redis)
    job = client.get(f"/jobs/{job_id}").json()
    assert (job["status"], job["progress"], job["stage"], job["error"]) == (
        "finished",
        1.0,
        "vectorize_floorplan",
        None,
    )
    scene = client.get(f"/projects/{project}/scene").json()
    assert (len(scene["walls"]), len(scene["openings"]), len(scene["rooms"])) == (
        7,
        4,
        2,
    )


def test_chained_job_waits_and_is_blocked_by_a_failure(client, project, redis):
    post = lambda stage, after=None: client.post(
        f"/projects/{project}/jobs/{stage}", params={"after": after} if after else {}
    ).json()["job_id"]
    first = post("vectorize_floorplan")  # fails: no floorplan uploaded
    second = post("register", after=first)
    assert client.get(f"/jobs/{second}").json()["status"] == "deferred"
    run_jobs(redis)
    assert client.get(f"/jobs/{first}").json()["status"] == "failed"
    assert client.get(f"/jobs/{second}").json()["status"] == "blocked"


def test_failed_job_reports_error(client, project, redis):
    job_id = client.post(f"/projects/{project}/jobs/vectorize_floorplan").json()[
        "job_id"
    ]
    run_jobs(redis)  # no floorplan uploaded
    job = client.get(f"/jobs/{job_id}").json()
    assert job["status"] == "failed" and "no floorplan uploaded" in job["error"]


def test_stage_prerequisites_and_bad_requests(client, project, redis):
    job_id = client.post(f"/projects/{project}/jobs/register", json={"k": 1}).json()[
        "job_id"
    ]
    run_jobs(redis)  # a fresh project has no plan yet
    job = client.get(f"/jobs/{job_id}").json()
    assert job["status"] == "failed" and "run vectorize_floorplan first" in job["error"]
    assert client.post(f"/projects/{project}/jobs/teleport").status_code == 404
    assert client.get("/jobs/does-not-exist").status_code == 404


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_extract_frames_drops_blurry(client, project, redis, tmp_path):
    video = tmp_path / "src.mp4"
    # 4 s at 10 fps: sharp test pattern for 2 s, then heavily blurred for 2 s.
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=10:duration=4",
         "-vf", "boxblur=luma_radius=12:luma_power=3:enable='gte(t,2)'", "-pix_fmt", "yuv420p", str(video)],
        check=True,
    )  # fmt: skip
    client.post(
        f"/projects/{project}/video?filename=walk.mp4", content=video.read_bytes()
    )
    job_id = client.post(f"/projects/{project}/jobs/extract_frames").json()["job_id"]
    run_jobs(redis)

    job = client.get(f"/jobs/{job_id}").json()
    assert job["status"] == "finished", job["error"]
    assert job["result"] == {"kept": 4, "dropped": 4}
    frames = tmp_path / project / "frames"
    index = json.loads((frames / "index.json").read_text())
    assert [f["t"] for f in index["frames"]] == [0.0, 0.5, 1.0, 1.5]
    assert sorted(p.name for p in frames.glob("*.jpg")) == [
        f["file"] for f in index["frames"]
    ]

    # start/end keep part of the video; times stay in the source video's clock
    job_id = client.post(
        f"/projects/{project}/jobs/extract_frames", json={"start": 1, "end": 3}
    ).json()["job_id"]
    run_jobs(redis)
    job = client.get(f"/jobs/{job_id}").json()
    assert job["result"] == {"kept": 2, "dropped": 2}, job["error"]
    index = json.loads((frames / "index.json").read_text())
    assert [f["t"] for f in index["frames"]] == [1.0, 1.5]


def test_model_manager_keeps_one_model():
    mm, loads = ModelManager(), []

    def loader(name):
        return lambda: loads.append(name) or name

    with mm.stage("a"):
        assert mm.get("vggt", loader("vggt")) == "vggt"
        mm.get("vggt", loader("vggt"))  # cached, not reloaded
        mm.get("spatiallm", loader("spatiallm"))  # evicts vggt
        assert mm.name == "spatiallm"
    assert loads == ["vggt", "spatiallm"]
    assert mm.model is None  # freed after the stage


def test_cors_allows_vite_dev_server(client):
    r = client.options(
        "/projects",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert r.headers["access-control-allow-origin"] == "http://localhost:5173"


APARTMENT = Path(__file__).parent / "fixtures" / "simple_apartment.json"
SPLIT = {
    "op": "add_wall",
    "wall": {"id": "n1", "a": [1.2, 0], "b": [1.2, 4], "thickness": 0.1, "height": 2.7},
}


def test_projects_crud(client, tmp_path):
    a = client.post("/projects", json={"name": "a"}).json()["id"]
    b = client.post("/projects", json={"name": "b"}).json()["id"]
    assert {p["id"] for p in client.get("/projects").json()} == {a, b}
    renamed = client.patch(f"/projects/{a}", json={"name": "flat"}).json()
    assert (renamed["id"], renamed["name"], renamed["floorplan"]) == (a, "flat", None)
    assert renamed["created"]
    files = {"file": ("plan.png", b"png", "image/png")}
    assert client.post(f"/projects/{a}/floorplan", files=files).status_code == 201
    assert client.get(f"/projects/{a}").json()["floorplan"] == "inputs/floorplan.png"
    assert client.get(f"/projects/{a}").json()["name"] == "flat"
    client.put(f"/projects/{a}/scene", json=json.loads(FIXTURE.read_text()))
    assert client.delete(f"/projects/{a}").status_code == 204
    assert client.get(f"/projects/{a}").status_code == 404
    assert not (tmp_path / a).exists()
    assert [p["id"] for p in client.get("/projects").json()] == [b]


def test_reference_uploads_are_kept(client, project):
    ids = [
        client.post(
            f"/projects/{project}/references", files={"file": (name, b"img")}
        ).json()["id"]
        for name in ("chair.jpg", "lamp.PNG")
    ]
    listed = client.get(f"/projects/{project}/references").json()
    assert sorted(r["id"] for r in listed) == sorted(ids)
    bad = client.post(f"/projects/{project}/references", files={"file": ("x.pdf", b"")})
    assert bad.status_code == 415

    assert client.delete(f"/projects/{project}/references/{ids[0]}").status_code == 204
    listed = client.get(f"/projects/{project}/references").json()
    assert [r["id"] for r in listed] == [ids[1]]
    assert client.delete(f"/projects/{project}/references/{ids[0]}").status_code == 404
    assert client.delete(f"/projects/{project}/references/x.*").status_code == 422


@pytest.fixture
def variant(client, project) -> str:
    base = json.loads(APARTMENT.read_text())
    assert client.post(f"/projects/{project}/bases", json=base).json() == {"version": 1}
    r = client.post(f"/projects/{project}/variants", json={"name": "Option A"})
    assert r.status_code == 201 and r.json()["base_version"] == 1
    return r.json()["id"]


def test_variant_needs_a_base(client, project):
    r = client.post(f"/projects/{project}/variants", json={"name": "A"})
    assert r.status_code == 409


def test_ops_preview_undo_redo(client, project, variant):
    url = f"/projects/{project}/variants/{variant}"
    rooms = lambda r: len(r.json()["rooms"])
    assert rooms(client.get(f"{url}/resolved")) == 6

    assert rooms(client.post(f"{url}/ops/preview", json=[SPLIT])) == 7
    assert client.get(url).json()["ops"] == []  # preview saved nothing

    r = client.post(f"{url}/ops", json=[SPLIT])
    assert r.status_code == 200 and rooms(r) == 7 and r.json()["warnings"] == []
    assert len(client.get(url).json()["ops"]) == 1

    bad = client.post(f"{url}/ops", json=[{"op": "remove_wall", "wall_id": "nope"}])
    assert bad.status_code == 422 and "unknown wall" in bad.json()["detail"]
    assert len(client.get(url).json()["ops"]) == 1  # all or nothing

    assert rooms(client.post(f"{url}/undo")) == 6
    assert client.post(f"{url}/undo").status_code == 409
    assert rooms(client.post(f"{url}/redo")) == 7
    assert client.post(f"{url}/redo").status_code == 409

    client.post(f"{url}/undo")
    client.post(f"{url}/ops", json=[{"op": "set_north", "deg": 30}])
    assert (
        client.post(f"{url}/redo").status_code == 409
    )  # a new op drops the redo stack


def test_ops_report_warnings(client, project, variant):
    r = client.post(
        f"/projects/{project}/variants/{variant}/ops",
        json=[{"op": "remove_wall", "wall_id": "s1"}],
    )
    assert "structural_wall_removed" in {w["code"] for w in r.json()["warnings"]}


def test_duplicate_rename_diff_delete(client, project, variant):
    root = f"/projects/{project}/variants"
    client.post(f"{root}/{variant}/ops", json=[SPLIT])
    copy = client.post(f"{root}/{variant}/duplicate", json={}).json()
    assert copy["name"] == "Option A (copy)" and len(copy["ops"]) == 1
    client.post(
        f"{root}/{copy['id']}/ops",
        json=[
            {"op": "remove_object", "object_id": "sofa"},
            {"op": "rename_room", "room_id": "kitchen", "label": "Galley"},
        ],
    )
    assert (
        client.patch(f"{root}/{copy['id']}", json={"name": "B"}).json()["name"] == "B"
    )
    d = client.get(f"{root}/diff", params={"a": variant, "b": copy["id"]}).json()
    assert d["objects"] == {"added": [], "removed": ["sofa"], "changed": []}
    assert d["rooms"]["changed"] == ["kitchen"] and d["walls"]["added"] == []
    assert {v["name"] for v in client.get(root).json()} == {"Option A", "B"}

    assert client.delete(f"{root}/{copy['id']}").status_code == 204
    assert client.get(f"{root}/{copy['id']}").status_code == 404
    assert client.get(f"{root}/{'0' * 32}").status_code == 404
    assert client.get(f"{root}/..%2F..%2Fproject").status_code == 404


def test_job_events_stream_until_final(client, project, redis, monkeypatch):
    from scaenographia.worker import stages

    def echo(project_id, params):
        report(0.5, "halfway")
        return {"echo": params}

    monkeypatch.setitem(stages.STAGES, "echo", echo)
    job_id = client.post(f"/projects/{project}/jobs/echo", json={"x": 1}).json()[
        "job_id"
    ]
    run_jobs(redis)
    with client.stream("GET", f"/jobs/{job_id}/events") as r:
        assert r.headers["content-type"].startswith("text/event-stream")
        events = [
            json.loads(line.removeprefix("data: "))
            for line in r.iter_lines()
            if line.startswith("data: ")
        ]
    assert [(e["status"], e["result"]) for e in events] == [
        ("finished", {"echo": {"x": 1}})
    ]
    assert client.get("/jobs/nope/events").status_code == 404


def test_base_from_legacy_scene(client, project):
    client.put(f"/projects/{project}/scene", json=json.loads(FIXTURE.read_text()))
    r = client.post(f"/projects/{project}/bases/from-scene")
    assert r.status_code == 201 and r.json() == {"version": 1}
    base = client.get(f"/projects/{project}/bases/1").json()
    kinds = {w["id"]: w["kind"] for w in base["walls"]}
    assert kinds["w7"] == "partition" and {kinds[w] for w in ("w1", "w3", "w6")} == {
        "exterior"
    }
    assert [(r["id"], r["type"]) for r in base["rooms"]] == [
        ("living", "living"),
        ("bedroom", "bedroom"),
    ]
    assert len(base["openings"]) == 4 and base["objects"] == []
    variant = client.post(f"/projects/{project}/variants", json={"name": "A"}).json()
    resolved = client.get(
        f"/projects/{project}/variants/{variant['id']}/resolved"
    ).json()
    assert {r["id"] for r in resolved["rooms"]} == {"living", "bedroom"}


def test_meta_keeps_underlay_and_dimensions(client, project):
    patch = {
        "underlayOpacity": 0.4,
        "underlayOffset": [1, 2],
        "dimensions": [[[0, 0], [3, 0]]],
    }
    meta = client.patch(f"/projects/{project}/meta", json=patch).json()
    assert meta["underlayOpacity"] == 0.4 and meta["dimensions"] == [[[0, 0], [3, 0]]]
    assert (
        client.patch(
            f"/projects/{project}/meta", json={"underlayOpacity": 2}
        ).status_code
        == 422
    )


def test_material_and_style_libraries(client):
    mats = client.get("/materials").json()
    assert mats["paint-white"]["kind"] == "color"
    assert {"default", "japandi", "industrial"} <= set(client.get("/styles").json())


def test_style_from_photos_then_mapped_then_applied(
    client, project, variant, monkeypatch
):
    from scaenographia.api import main
    from scaenographia.scene.models import StyleSpec

    spec = StyleSpec(name="Warm", palette=["#c27a5a"], furniture=[], mood=["warm"], lighting=[],
                     roles=[{"role": "walls", "kind": "paint", "colour": "#c27a5a", "finish": "matte"}])  # fmt: skip
    seen = {}
    monkeypatch.setattr(
        main,
        "describe_style",
        lambda images, text: seen.update(n=len(images), text=text) or spec,
    )
    ref = client.post(
        f"/projects/{project}/references", files={"file": ("a.jpg", b"img")}
    ).json()["id"]
    r = client.post(
        f"/projects/{project}/style-spec",
        json={"reference_image_ids": [ref], "text": "warm"},
    )
    assert (
        r.status_code == 200
        and r.json()["name"] == "Warm"
        and seen == {"n": 1, "text": "warm"}
    )
    assert (
        client.post(
            f"/projects/{project}/style-spec", json={"reference_image_ids": ["0" * 32]}
        ).status_code
        == 404
    )

    mapped = client.post(
        "/styles/map",
        json={"spec": r.json(), "project_id": project, "variant_id": variant},
    ).json()
    style = mapped["style"]
    ops = [{"op": "add_material", "material": m} for m in mapped["new_materials"]]
    ops += [
        {"op": "set_style", "style": style},
        {"op": "apply_style", "style_id": style["id"], "scope": "house"},
    ]
    res = client.post(f"/projects/{project}/variants/{variant}/ops", json=ops).json()
    walls = res["surfaces"]["wall:p3:b"]
    assert (
        walls["source"] == "house" and walls["material_id"] == style["roles"]["walls"]
    )
    assert walls["material_id"] in res["materials"]


def test_daylight_follows_the_site_and_north(client, project, variant):
    url = f"/projects/{project}/variants/{variant}"
    site = {"latitude": 51.4769, "longitude": 0.0, "timezone": "UTC"}
    ops = [{"op": "set_site", "site": site}, {"op": "set_north", "deg": 90}]
    assert client.post(f"{url}/ops", json=ops).status_code == 200
    d = client.get(f"{url}/daylight", params={"date": "2024-03-20"}).json()
    assert len(d["path"]) == 144 and d["site"] == site
    noon = next(s for s in d["path"] if s["minute"] == d["presets"]["midday"])
    x, y, z = noon["direction"]
    assert (
        x < -0.7 and abs(y) < 0.1 and z > 0.5
    )  # north is to the right: the noon sun is left
    bad = client.post(
        f"{url}/ops",
        json=[{"op": "set_site", "site": {**site, "timezone": "Mars/Base"}}],
    )
    assert bad.status_code == 422


def test_space_plan_exports(client, project, variant):
    url = f"/projects/{project}/variants/{variant}"
    pdf = client.get(f"{url}/space-plan.pdf")
    assert pdf.status_code == 200 and pdf.content.startswith(b"%PDF")
    assert pdf.headers["content-type"] == "application/pdf"
    svg = client.get(f"{url}/space-plan/4.svg", params={"paper": "A4"})
    assert svg.status_code == 200 and "Room schedule" in svg.text
    assert client.get(f"{url}/space-plan/5.svg").status_code == 404
    too_small = client.get(f"{url}/space-plan.pdf", params={"paper": "A4", "scale": 50})
    assert too_small.status_code == 422 and "does not fit" in too_small.json()["detail"]


def test_render_passes_upload_list_and_approve(client, project, variant, tmp_path):
    import io

    import numpy as np
    from PIL import Image

    def png(a):
        buf = io.BytesIO()
        Image.fromarray(a.astype(np.uint8)).save(buf, "PNG")
        return buf.getvalue()

    w, h = 1024, 576
    ids = np.ones((h, w), "<u2")  # every pixel is surface 1
    meta = {
        "variant_id": variant,
        "camera": {
            "eye": [1, 1, 1.5],
            "target": [3, 3, 1],
            "fov_deg": 50,
            "width": w,
            "height": h,
        },
        "legend": {"1": "floor:living"},
    }
    files = {
        "beauty": ("b.png", png(np.full((h, w, 3), 200))),
        "normals": ("n.png", png(np.full((h, w, 3), 128))),
        "ids": ("i.u16", ids.tobytes()),
        "depth": ("d.f32", np.full((h, w), 3.0, "<f4").tobytes()),
    }
    url = f"/projects/{project}/renders"
    r = client.post(url, data={"meta": json.dumps(meta)}, files=files)
    assert r.status_code == 201, r.text
    rid = r.json()["id"]
    assert r.json()["room_id"] == "living" and r.json()["legend"][0]["role"] == "floor"
    assert (
        client.get(f"/projects/{project}/artifacts/renders/{rid}/depth.png").status_code
        == 200
    )
    assert [e["id"] for e in client.get(url).json()] == [rid]

    bad = dict(meta, camera=dict(meta["camera"], width=1000))
    assert (
        client.post(url, data={"meta": json.dumps(bad)}, files=files).status_code == 422
    )
    assert (
        client.put(
            f"{url}/{rid}/outputs/1/approved", json={"approved": True}
        ).status_code
        == 404
    )
    assert (
        client.put(
            f"{url}/..%2F/outputs/1/approved", json={"approved": True}
        ).status_code
        == 404
    )

    # An output, as the stage writes it, can be approved.
    from datetime import UTC, datetime

    from scaenographia.render.passes import RenderOutput

    out = RenderOutput(
        id="1", render_id=rid, variant_id=variant, room_id="living",
        image=f"renders/{rid}/outputs/1.png", backend="flux2_klein4b", model="m", seed=1,
        prompt="p", negative_prompt="n", strengths={}, lighting=None, extra_text="",
        reference=None, style_lock=None, created=datetime.now(UTC),
    )  # fmt: skip
    (tmp_path / project / out.image).with_suffix(".json").write_text(
        out.model_dump_json()
    )
    ok = client.put(f"{url}/{rid}/outputs/1/approved", json={"approved": True})
    assert ok.status_code == 200 and ok.json()["approved"] is True
    assert client.get(url).json()[0]["outputs"][0]["approved"] is True
    names = {b["name"] for b in client.get("/render/backends").json()}
    assert names == {"qwen_edit", "qwen_controlnet", "flux2_klein4b"}

    # A queued render shows in render-jobs with its view; deleting the last image drops the view.
    jobs_url = f"/projects/{project}/render-jobs"
    job = client.post(
        f"/projects/{project}/jobs/render_concept", json={"render_id": rid}
    )
    listed = client.get(jobs_url).json()
    assert [(j["id"], j["render_id"], j["status"]) for j in listed] == [
        (job.json()["job_id"], rid, "queued")
    ]
    assert client.delete(f"{url}/{rid}/outputs/2").status_code == 404
    assert client.delete(f"{url}/{rid}/outputs/1").status_code == 204
    assert client.get(url).json() == []
    assert client.delete(f"{url}/{rid}").status_code == 404
