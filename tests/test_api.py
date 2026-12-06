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
