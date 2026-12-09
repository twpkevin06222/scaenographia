"""Phase 3 end to end, through the API and the worker as the web app drives them:

the phase-1 plan (vectorized, CubiCasa5k mocked) as a variant -> a style read from a reference
photo (VLM mocked), mapped to materials and applied -> a downlight grid by region prompt -> a
seating zone furnished by region prompt (VLM mocked) -> space-plan PDF -> a concept render from
3D-view passes (diffusion mocked) -> glTF export.

The mocks stand in for model outputs only; every stage, resolver, op and file in between is real.
"""

import io
import json
import struct

import numpy as np
from PIL import Image
from test_phase1 import PLAN, _run, _vlm, api  # noqa: F401  (api: the fixture)
from test_segmenter import TRUTH, cubicasa_output
from test_space_plan import _pdf_pages

from scaenographia.ichnographia import segmenter
from scaenographia.prompting.client import ToolCall
from scaenographia.prompting.tools import FurnishZone, LightGrid
from scaenographia.render import diffusion
from scaenographia.scene.models import RoleSpec, StyleSpec
from scaenographia.worker import models

SCALE = 0.01  # the plan is 1 cm a pixel
W, H = 1024, 576
OAK, PLASTER = "#b08850", "#ece4d6"
SPEC = StyleSpec(
    name="Warm Nordic",
    palette=[OAK, PLASTER, "#5a5a55"],
    roles=[
        RoleSpec(
            role="floor", kind="wood", colour=OAK, finish="matte", pattern="plank"
        ),
        RoleSpec(role="walls", kind="paint", colour=PLASTER, finish="matte"),
    ],
    furniture=["light oak", "rounded forms", "linen"],
    mood=["calm", "warm"],
    lighting=["warm 2700K", "indirect"],
)


def _png(a: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(a.astype(np.uint8)).save(buf, "PNG")
    return buf.getvalue()


def _glb_json(glb: bytes) -> dict:
    n = struct.unpack_from("<I", glb, 12)[0]
    return json.loads(glb[20 : 20 + n])


def test_phase3(api, monkeypatch):  # noqa: F811
    client, redis = api

    # 1. The phase-1 plan as a base and a variant; its big room is the living room.
    pid = client.post("/projects", json={"name": "flat"}).json()["id"]
    up = client.post(
        f"/projects/{pid}/floorplan", files={"file": ("plan.png", PLAN.read_bytes())}
    )
    client.patch(
        f"/projects/{pid}/meta",
        json={"floorplan": up.json()["path"], "metresPerPx": SCALE},
    )
    width = Image.open(PLAN).width
    monkeypatch.setattr(segmenter, "load_model", lambda: "cubicasa5k")
    monkeypatch.setattr(
        segmenter,
        "predict",
        lambda model, rgb: cubicasa_output(TRUTH, px=100 * rgb.shape[1] / width),
    )
    _run(client, redis, pid, "vectorize_floorplan", {"metres_per_px": SCALE})
    assert client.post(f"/projects/{pid}/bases/from-scene").status_code == 201
    vid = client.post(f"/projects/{pid}/variants", json={"name": "Concept A"}).json()[
        "id"
    ]
    ops = f"/projects/{pid}/variants/{vid}/ops"
    r = client.get(f"/projects/{pid}/variants/{vid}/resolved").json()
    living = max(r["rooms"], key=lambda x: x["area"])
    r = client.post(
        ops, json=[{"op": "set_room_type", "room_id": living["id"], "type": "living"}]
    ).json()
    xs, ys = zip(*living["polygon"]["exterior"], strict=True)
    box = {
        "kind": "box",
        "points": [[min(xs) + 0.2, min(ys) + 0.2], [max(xs) - 0.2, max(ys) - 0.2]],
    }

    # 2. Style from a reference photo: the VLM reads it, the mapper picks materials, applied
    #    house-wide. The VLM only describes; material ids come from the mapper.
    photo = _png(np.full((300, 400, 3), [176, 136, 80]))
    ref = client.post(
        f"/projects/{pid}/references", files={"file": ("room.png", photo)}
    ).json()["id"]
    asked: list = []
    monkeypatch.setattr("scaenographia.styling.spec.extract_json",
                        lambda messages, model, client=None: asked.append(messages) or SPEC.model_copy(deep=True))  # fmt: skip
    spec = client.post(
        f"/projects/{pid}/style-spec",
        json={"reference_image_ids": [ref], "text": "calm, warm"},
    ).json()
    assert spec["name"] == "Warm Nordic" and "calm, warm" in json.dumps(asked[0])
    mapped = client.post(
        "/styles/map", json={"spec": spec, "project_id": pid, "variant_id": vid}
    ).json()
    r = client.post(ops, json=[
        *({"op": "add_material", "material": m} for m in mapped["new_materials"]),
        {"op": "set_style", "style": mapped["style"]},
        {"op": "apply_style", "style_id": mapped["style"]["id"], "scope": "house", "room_id": None, "surfaces": []},
    ]).json()  # fmt: skip
    floor = r["surfaces"][f"floor:{living['id']}"]
    assert (
        floor["source"] == "house"
        and floor["material_id"] == mapped["style"]["roles"]["floor"]
    )
    assert "wood" in r["materials"][floor["material_id"]]["tags"]
    assert all(
        s["source"] == "house"
        for k, s in r["surfaces"].items()
        if k.startswith("wall:") and s["room_id"]
    )

    # 3. Lights: a downlight grid over the living room, by region prompt.
    _vlm(
        monkeypatch,
        ToolCall(
            "light_grid",
            LightGrid(kind="downlight", spacing_m=1.2, colour_temp_k=2700, lumens=600),
        ),
    )
    plan = client.post(f"/projects/{pid}/region-prompt",
                       json={"variant_id": vid, "region": box, "text": "warm downlights, 1.2 m apart"}).json()  # fmt: skip
    [call] = plan["calls"]
    assert call["error"] is None, call["error"]
    r = client.post(ops, json=call["candidates"][0]["ops"]).json()
    lights = [lt for lt in r["lights"].values() if lt["room_id"] == living["id"]]
    assert len(lights) >= 4 and all(lt["kind"] == "downlight" for lt in lights)

    # 4. Furnish the seating zone, by region prompt: the program solver places the pieces.
    _vlm(
        monkeypatch,
        ToolCall(
            "furnish_zone",
            FurnishZone(purpose="seating", program="living", zone="seating"),
        ),
    )
    plan = client.post(f"/projects/{pid}/region-prompt",
                       json={"variant_id": vid, "region": box, "text": "a seating area here"}).json()  # fmt: skip
    [call] = plan["calls"]
    assert call["error"] is None, call["error"]
    r = client.post(ops, json=call["candidates"][0]["ops"]).json()
    placed = {o["category"]: o for o in r["scene"]["objects"]}
    assert {"sofa", "coffee_table"} <= placed.keys()
    assert all(o["id"] in r["poses"] for o in r["scene"]["objects"])
    assert not [w for w in r["warnings"] if w["severity"] == "error"], r["warnings"]

    # 5. The space plan PDF: furniture, finishes, lighting, schedule.
    res = client.get(f"/projects/{pid}/variants/{vid}/space-plan.pdf")
    assert res.status_code == 200 and res.content.startswith(b"%PDF")
    assert _pdf_pages(res.content) == 4  # furniture, finishes, lighting, schedule
    finishes = client.get(f"/projects/{pid}/variants/{vid}/space-plan/2.svg").text
    lighting = client.get(f"/projects/{pid}/variants/{vid}/space-plan/3.svg").text
    assert r["materials"][floor["material_id"]]["name"] in finishes
    assert f"Downlight × {len(r['lights'])}" in lighting

    # 6. Render this view: passes from the 3D view (floor left, sofa right), then the stage.
    sofa = placed["sofa"]["id"]
    ids = np.zeros((H, W, 3), np.uint8)
    ids[:, : W // 2, 0], ids[:, W // 2 :, 0] = 1, 2
    depth = np.full((H, W), 3.0, np.float32)
    meta = {"variant_id": vid, "view": "Sofa", "legend": {1: f"floor:{living['id']}", 2: f"object:{sofa}:body"},
            "camera": {"eye": [*living["seed"], 1.5], "target": [r["poses"][sofa]["x"], r["poses"][sofa]["y"], 0.6],
                       "fov_deg": 50, "width": W, "height": H}}  # fmt: skip
    files = {"beauty": _png(np.full((H, W, 3), 200)), "normals": _png(np.full((H, W, 3), 128)),
             "ids": _png(ids), "depth": depth.astype("<f4").tobytes()}  # fmt: skip
    up = client.post(f"/projects/{pid}/renders", data={"meta": json.dumps(meta)},
                     files={k: (k, v) for k, v in files.items()})  # fmt: skip
    assert up.status_code == 201, up.text
    render_id = up.json()["id"]
    assert up.json()["room_id"] == living["id"]

    calls: list[str] = []
    jobs: list[dict] = []

    def backend(job, path):
        calls.append("run")
        jobs.append(job)
        Image.new("RGB", (job["width"], job["height"]), "#c8a878").save(job["out"])
        return {"load_s": 1.0, "run_s": 2.0, "peak_vram_mb": 1234}

    monkeypatch.setattr(models, "_llm_post", lambda path: calls.append(path) or True)
    monkeypatch.setattr(diffusion, "run_backend", backend)
    out = _run(client, redis, pid, "render_concept",
               {"render_id": render_id, "backend": "flux2_klein4b", "lighting": "evening", "extra_text": "linen sofa"})  # fmt: skip
    assert calls == ["/sleep?level=1", "run", "/wake_up"]
    prompt = jobs[0]["prompt"]
    assert "living room" in prompt and "linen sofa" in prompt and "calm" in prompt
    assert (
        f"Lamps: {len(lights)} downlights." in prompt
    )  # plural, as a caption would say it
    [entry] = client.get(f"/projects/{pid}/renders").json()
    [o] = entry["outputs"]
    assert (o["variant_id"], o["room_id"], o["backend"], o["lighting"]) == (
        vid,
        living["id"],
        "flux2_klein4b",
        "evening",
    )
    assert (
        out["image"] == o["image"]
        and o["seed"] == diffusion.variant_seed(vid)
        and o["prompt"] == prompt
    )
    assert client.get(f"/projects/{pid}/artifacts/{o['image']}").status_code == 200

    # 7. glTF for Blender and Unity: the styled, lit, furnished variant.
    res = client.get(f"/projects/{pid}/variants/{vid}/export.glb")
    assert res.status_code == 200 and res.content[:4] == b"glTF"
    doc = _glb_json(res.content)
    names = {n["name"] for n in doc["nodes"]}
    assert {
        f"Room {living['id']}",
        f"object.{sofa}",
        *(f"light.{k}" for k in r["lights"]),
    } <= names
    assert floor["material_id"] in {m["name"] for m in doc["materials"]}
    assert len(doc["extensions"]["KHR_lights_punctual"]["lights"]) == len(r["lights"])
    floor_mesh = next(m for m in doc["meshes"] if m["name"] == f"{living['id']}.Floor")
    assert "TEXCOORD_1" in floor_mesh["primitives"][0]["attributes"]
