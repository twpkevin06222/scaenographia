"""Phase 1 end to end, through the API and the worker as the web app drives them:

create project -> upload plan -> vectorize (CubiCasa5k mocked) -> accept the draft -> calibrate
the scale -> region prompt a partition (VLM mocked) -> region prompt a reference object (SAM,
VLM, SigLIP and TRELLIS.2 mocked) -> validation warnings -> DXF export.

The mocks stand in for model outputs only; every stage, resolver, op and file in between is real.
"""

import io
import json
from pathlib import Path

import ezdxf
import fakeredis
import numpy as np
import pytest
import trimesh
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
from rq import SimpleWorker
from test_segmenter import TRUTH, cubicasa_output

from scaenographia.api.main import app, get_redis
from scaenographia.ichnographia import segmenter
from scaenographia.objects import catalog as catalog_mod
from scaenographia.objects import pipeline, retrieval, segment
from scaenographia.objects.reading import ObjectReading, ReadDimensions
from scaenographia.prompting.client import ToolCall
from scaenographia.prompting.tools import (
    AddPartition,
    PartitionOpening,
    PlaceObjectInRegion,
)

PLAN = Path(__file__).parents[1] / "fixtures" / "legacy_apartment.png"
WRONG_SCALE = (
    0.008  # the editor's guess before calibration; the plan is really 1 cm a pixel
)
OBJECT_BOX = (120, 80, 520, 330)  # the table in the reference photo, pixels


@pytest.fixture
def api(tmp_path, monkeypatch):
    redis = fakeredis.FakeRedis()
    monkeypatch.setenv("SCAENOGRAPHIA_DATA", str(tmp_path / "data"))
    # New catalogue objects go to a temporary assets folder, not this machine's.
    assets = tmp_path / "assets"
    monkeypatch.setattr(catalog_mod, "LOCAL_CATALOG", assets / "catalog.local.json")
    monkeypatch.setattr(pipeline, "ASSETS", assets)
    monkeypatch.setattr(pipeline, "LOCAL", assets / "local")
    app.dependency_overrides[get_redis] = lambda: redis
    yield TestClient(app), redis
    app.dependency_overrides.clear()


def _run(
    client: TestClient, redis, pid: str, stage: str, params: dict | None = None
) -> dict:
    job = client.post(f"/projects/{pid}/jobs/{stage}", json=params or {}).json()[
        "job_id"
    ]
    SimpleWorker(["gpu"], connection=redis).work(burst=True)
    status = client.get(f"/jobs/{job}").json()
    assert status["status"] == "finished", status["error"]
    return status["result"]


def _vlm(monkeypatch, *calls: ToolCall) -> dict:
    """The local VLM answers with these tool calls; returns what it was asked."""
    seen: dict = {}

    def fake(messages, tools, client=None):
        seen["text"] = json.dumps(messages[-1]["content"])
        return list(calls)

    monkeypatch.setattr("scaenographia.prompting.resolvers.call_tools", fake)
    return seen


def _photo() -> bytes:
    img = Image.new("RGB", (640, 420), "white")
    ImageDraw.Draw(img).rectangle(OBJECT_BOX, fill=(120, 80, 40))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def _mock_object_models(monkeypatch):
    def sam_segment(predictor, rgb, point=None, box=None):
        assert box is not None  # the viewer sends the dragged box
        mask = np.zeros(rgb.shape[:2], bool)
        x0, y0, x1, y1 = OBJECT_BOX
        mask[y0 : y1 + 1, x0 : x1 + 1] = True
        return mask, 0.98

    def vlm_read(cutout, reference, categories, client=None):
        assert "dining_table" in categories
        return ObjectReading(
            category="dining_table", style_tags=["oak", "rustic"], materials=["wood"],
            colours=["brown"], confidence=0.9,
            dimensions=ReadDimensions(width_cm=160, depth_cm=90, height_cm=75,
                                      source_text="W 160 x D 90 x H 75 cm"),
        )  # fmt: skip

    def trellis(image, out, seed=0, faces=None):
        top = trimesh.creation.box(
            (1.6, 0.05, 0.9), trimesh.transformations.translation_matrix((0, 0.72, 0))
        )
        legs = [
            trimesh.creation.box((0.06, 0.7, 0.06), trimesh.transformations.translation_matrix((x, 0.35, z)))
            for x in (-0.75, 0.75) for z in (-0.4, 0.4)
        ]  # fmt: skip
        trimesh.Scene([top, *legs]).export(out)
        return {"model": "TRELLIS.2 (mocked)", "seconds": 0.0}

    monkeypatch.setattr(segment, "load_model", lambda: "sam2")
    monkeypatch.setattr(segment, "segment", sam_segment)
    monkeypatch.setattr(pipeline, "read_object", vlm_read)
    monkeypatch.setattr(retrieval, "load_model", lambda: "siglip2")
    # Nothing in the catalogue looks like it: every entry is orthogonal to the cutout.
    monkeypatch.setattr(retrieval, "embed", lambda pack, images: [np.array([1.0, 0.0])])
    monkeypatch.setattr(
        retrieval,
        "index",
        lambda pack, catalog: {k: np.array([0.0, 1.0]) for k in catalog},
    )
    monkeypatch.setattr(pipeline, "generate", trellis)


def _codes(resolved: dict) -> set[str]:
    return {w["code"] for w in resolved["warnings"]}


def test_phase1(api, monkeypatch, tmp_path):
    client, redis = api

    # 1. Project and plan.
    pid = client.post("/projects", json={"name": "flat"}).json()["id"]
    up = client.post(
        f"/projects/{pid}/floorplan", files={"file": ("plan.png", PLAN.read_bytes())}
    )
    assert up.status_code == 201
    client.patch(
        f"/projects/{pid}/meta",
        json={"floorplan": up.json()["path"], "metresPerPx": WRONG_SCALE},
    )

    # 2. Vectorize at the uncalibrated scale (the model is mocked with a perfect read).
    monkeypatch.setattr(segmenter, "load_model", lambda: "cubicasa5k")
    # A perfect read of the image the stage passes in (it resizes the plan first).
    width = Image.open(PLAN).width
    monkeypatch.setattr(
        segmenter,
        "predict",
        lambda model, rgb: cubicasa_output(TRUTH, px=100 * rgb.shape[1] / width),
    )
    drafted = _run(
        client, redis, pid, "vectorize_floorplan", {"metres_per_px": WRONG_SCALE}
    )
    assert (drafted["walls"], drafted["openings"], drafted["rooms"]) == (7, 4, 2)

    # 3. Accept the draft: it becomes the base scene; design work happens in a variant.
    assert client.post(f"/projects/{pid}/bases/from-scene").status_code == 201
    vid = client.post(f"/projects/{pid}/variants", json={"name": "Concept A"}).json()[
        "id"
    ]
    r = client.get(f"/projects/{pid}/variants/{vid}/resolved").json()
    assert len(r["rooms"]) == 2 and not _codes(r) & {
        "structural_wall_edited",
        "structural_wall_removed",
    }

    area = sum(x["area"] for x in r["rooms"])

    # 4. Calibrate: the longest wall is drawn short; the user types its real length.
    def longest(scene: dict) -> float:
        return max(
            float(np.hypot(*np.subtract(w["b"], w["a"]))) for w in scene["walls"]
        )

    true_len = max(w.length for w in TRUTH.walls)
    factor = true_len / longest(r["scene"])
    assert factor == pytest.approx(1 / 0.8, rel=0.02)
    r = client.post(
        f"/projects/{pid}/variants/{vid}/ops",
        json=[{"op": "scale_plan", "factor": factor}],
    ).json()
    assert longest(r["scene"]) == pytest.approx(true_len, abs=1e-6)
    assert sum(x["area"] for x in r["rooms"]) == pytest.approx(
        area * factor**2
    )  # re-derived
    # Rescaling corrects the drawing, not the house: no structural-edit warnings.
    assert not _codes(r) & {"structural_wall_edited", "structural_wall_removed"}
    client.patch(f"/projects/{pid}/meta", json={"metresPerPx": WRONG_SCALE * factor})

    # 5. Region prompt: a partition with a door across the largest room (VLM mocked).
    room = max(r["rooms"], key=lambda x: x["area"])
    xs, ys = zip(*room["polygon"]["exterior"], strict=True)
    mid_x = (min(xs) + max(xs)) / 2
    line = {"kind": "line", "points": [[mid_x, min(ys) + 0.3], [mid_x, max(ys) - 0.3]]}
    seen = _vlm(monkeypatch, ToolCall("add_partition", AddPartition(
        kind="partition", opening=PartitionOpening(type="door", position="centre"))))  # fmt: skip
    plan = client.post(f"/projects/{pid}/region-prompt", json={
        "variant_id": vid, "region": line, "text": "a partition here with a door in the middle"}).json()  # fmt: skip
    assert "a partition here" in seen["text"]
    [call] = plan["calls"]
    assert call["error"] is None and call["candidates"]
    ops = call["candidates"][0]["ops"]
    ghost = client.post(f"/projects/{pid}/variants/{vid}/ops/preview", json=ops).json()
    assert len(ghost["rooms"]) == 3  # previewed, not saved yet
    assert len(client.get(f"/projects/{pid}/variants/{vid}").json()["ops"]) == 1
    r = client.post(f"/projects/{pid}/variants/{vid}/ops", json=ops).json()
    assert len(r["rooms"]) == 3
    new_id = next(op["wall"]["id"] for op in ops if op["op"] == "add_wall")
    wall = next(w for w in r["scene"]["walls"] if w["id"] == new_id)
    assert wall["a"][0] == pytest.approx(mid_x) and wall["b"][0] == pytest.approx(mid_x)
    assert any(
        o["wall_id"] == wall["id"] and o["type"] == "door"
        for o in r["scene"]["openings"]
    )

    # 6. Reference object: cut out, read, no catalogue match, so generated (models mocked).
    _mock_object_models(monkeypatch)
    ref = client.post(
        f"/projects/{pid}/references", files={"file": ("table.png", _photo())}
    ).json()["id"]
    cut = _run(
        client,
        redis,
        pid,
        "segment_reference",
        {"reference_id": ref, "box": list(OBJECT_BOX)},
    )
    reading = _run(client, redis, pid, "read_reference", {"draft_id": cut["draft_id"]})
    assert reading["category"] == "dining_table"
    made = _run(
        client, redis, pid, "make_object", {"draft_id": cut["draft_id"], "mode": "auto"}
    )
    assert (made["source"], made["dims_from"]) == ("generated", "read")
    item = client.get("/catalog").json()[made["asset_id"]]
    assert item["size"] == pytest.approx([1.6, 0.9, 0.75])
    assert item["provenance"]["reference_image"] == f"{pid}/{ref}"
    asset = tmp_path / "assets" / "local" / made["asset_id"]
    assert {p.name for p in asset.iterdir()} == {"model.glb", "symbol.svg", "thumb.png"}

    # "This table here": a box in the room on the other side of the partition.
    rooms = sorted(r["rooms"], key=lambda x: -x["area"])
    xs, ys = zip(*rooms[0]["polygon"]["exterior"], strict=True)
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    region = {"kind": "box", "points": [[cx - 1.0, cy - 0.6], [cx + 1.0, cy + 0.6]]}
    seen = _vlm(monkeypatch, ToolCall("place_object_in_region",
                                      PlaceObjectInRegion(reference_object_id=ref, fit="exact")))  # fmt: skip
    plan = client.post(f"/projects/{pid}/region-prompt", json={
        "variant_id": vid, "region": region, "text": "this table here", "reference_image_ids": [ref]}).json()  # fmt: skip
    assert (
        made["asset_id"] in seen["text"]
    )  # the VLM is told about the object made from the image
    [call] = plan["calls"]
    assert call["error"] is None, call["error"]
    r = client.post(
        f"/projects/{pid}/variants/{vid}/ops", json=call["candidates"][0]["ops"]
    ).json()
    [obj] = r["scene"]["objects"]
    assert (obj["asset_id"], obj["category"], obj["source"]) == (
        made["asset_id"],
        "dining_table",
        "reference",
    )
    assert (obj["dims"]["w"], obj["dims"]["d"]) == pytest.approx((1.6, 0.9))

    # 7. Validation: the design is clean; a second table on top of the first is flagged.
    assert not [w for w in r["warnings"] if w["severity"] == "error"], r["warnings"]
    assert "object_overlap" not in _codes(r)
    again = client.post(f"/projects/{pid}/region-prompt", json={
        "variant_id": vid, "region": region, "text": "this table here", "reference_image_ids": [ref]}).json()  # fmt: skip
    ghost = client.post(f"/projects/{pid}/variants/{vid}/ops/preview",
                        json=again["calls"][0]["candidates"][0]["ops"]).json()  # fmt: skip
    overlap = [w for w in ghost["warnings"] if w["code"] == "object_overlap"]
    assert overlap and set(overlap[0]["ids"]) >= {obj["id"]}

    # 8. DXF export of the variant.
    res = client.get(f"/projects/{pid}/variants/{vid}/export.dxf")
    assert res.status_code == 200
    path = tmp_path / "plan.dxf"
    path.write_bytes(res.content)
    doc = ezdxf.readfile(path)
    msp = doc.modelspace()
    layers = {e.dxf.layer for e in msp}
    assert {
        "WALLS_AS_BUILT",
        "WALLS_PROPOSED",
        "DOORS",
        "WINDOWS",
        "ROOMS",
        "FURNITURE",
    } <= layers
    assert (
        "WALLS_DEMOLISHED" not in layers
    )  # calibration rescaled walls; it removed none
    blocks = {b.name for b in doc.blocks}
    assert "DINING_TABLE_1600x900" in blocks  # the reference table, at its real size
