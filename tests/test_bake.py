"""Baking renders into planar textures: synthetic renders of a known room from known cameras
(a ray caster over the same planes), so the baked texels can be checked against the truth."""

import io
import json
import struct
import uuid
from datetime import UTC, datetime

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("torch")

from scaenographia import variant_store
from scaenographia.design.ops import AddBuiltIn, OpError, SetMaterial
from scaenographia.design.variants import resolve
from scaenographia.export.gltf import to_glb
from scaenographia.render import bake
from scaenographia.render.passes import (
    LegendEntry,
    RenderCamera,
    RenderOutput,
    save_passes,
)
from scaenographia.scene import Room, Scene, Wall
from scaenographia.scene.models import BuiltInRun, Material
from scaenographia.storage import project_dir
from scaenographia.styling.library import texture_file

SURFACES = ["wall:top:a", "floor:r", "builtin:k:front"]


def _wall(wid: str, a, b) -> Wall:
    return Wall(id=wid, a=a, b=b, thickness=0.2, height=2.6, kind="exterior")


def room() -> Scene:
    """4 x 3 m, a kitchen run along the top wall (its face a looks into the room)."""
    return Scene(
        walls=[_wall("top", (0, 0), (4, 0)), _wall("right", (4, 0), (4, 3)),
               _wall("bottom", (4, 3), (0, 3)), _wall("left", (0, 3), (0, 0))],
        rooms=[Room(id="r", label="Kitchen", seed=(2, 1.5))],
    )  # fmt: skip


KITCHEN = AddBuiltIn(
    run=BuiltInRun(id="k", family="kitchen", room_id="r", wall_id="top", side="left",
                   start_m=0.6, length_m=2.4, modules=[])
)  # fmt: skip


@pytest.fixture(scope="module")
def r():
    return resolve(room(), [KITCHEN])


def cam(eye, target, w=400, h=300, fov=70.0) -> RenderCamera:
    return RenderCamera(eye=eye, target=target, fov_deg=fov, width=w, height=h)


FRONTAL = cam((2.0, 2.7, 1.4), (2.0, 0.0, 1.0))
OBLIQUE = cam((3.6, 2.4, 1.7), (0.6, 0.2, 0.7))
GRAZING = cam((3.8, 0.9, 1.3), (0.2, 0.5, 1.2))


def rect_of(planes: list[bake.Plane]) -> bake.Rect:
    return (min(p.rect[0] for p in planes), min(p.rect[1] for p in planes),
            max(p.rect[2] for p in planes), max(p.rect[3] for p in planes))  # fmt: skip


def uv_colour(key: str, planes, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Colour that encodes the texel's own UV: red is u, green is v across the surface."""
    u0, v0, u1, v1 = rect_of(planes)
    return np.column_stack(
        [(u - u0) / (u1 - u0), (v - v0) / (v1 - v0), np.full(len(u), 0.5)]
    )


def decode(planes, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    u0, v0, u1, v1 = rect_of(planes)
    return u0 + rgb[..., 0] * (u1 - u0), v0 + rgb[..., 1] * (v1 - v0)


def render(r, c: RenderCamera, colour=uv_colour, extra=()):
    """Ray-cast every wall face, floor and built-in front (plus `extra` (key, planes) occluders):
    image (h, w, 3) in 0..1, view depth (h, w) (BACKGROUND where nothing) and the key per pixel."""
    k, rot, eye = bake.camera_matrices(c)
    ys, xs = np.mgrid[0 : c.height, 0 : c.width] + 0.5
    rays = (
        np.linalg.inv(k) @ np.stack([xs.ravel(), ys.ravel(), np.ones(xs.size)])
    ).T @ rot
    best = np.full(len(rays), np.inf)
    img = np.zeros((len(rays), 3))
    key_at = np.full(len(rays), "", dtype=object)
    keys = [k for k in r.surfaces if bake.is_planar(k)]
    for key, planes in [*((k, bake.planes(r, k)) for k in keys), *extra]:
        for p in planes:
            n = np.cross(p.eu, p.ev)
            with np.errstate(divide="ignore", invalid="ignore"):
                t = ((p.origin - eye) @ n) / (
                    rays @ n
                )  # view depth: rays have unit view z
            x = eye + t[:, None] * rays
            u, v = (x - p.origin) @ p.eu, (x - p.origin) @ p.ev
            hit = (t > 1e-6) & (t < best) & (u >= p.rect[0]) & (u <= p.rect[2])
            hit &= (v >= p.rect[1]) & (v <= p.rect[3])
            best[hit] = t[hit]
            img[hit] = colour(key, planes, u[hit], v[hit])
            key_at[hit] = key
    depth = np.where(np.isfinite(best), best, bake.BACKGROUND)
    shape = (c.height, c.width)
    return img.reshape(*shape, 3), depth.reshape(shape), key_at.reshape(shape)


def id_pass(key_at: np.ndarray) -> tuple[dict[int, str], np.ndarray]:
    legend = {i + 1: k for i, k in enumerate(sorted({k for k in key_at.ravel() if k}))}
    ids = np.zeros(key_at.shape, np.int32)
    for i, k in legend.items():
        ids[key_at == k] = i
    return legend, ids


def view(r, c: RenderCamera, colour=uv_colour, extra=()) -> bake.View:
    img, depth, key_at = render(r, c, colour, extra)
    legend, ids = id_pass(key_at)
    entries = [LegendEntry(id=i, key=k, room_id=None, role=None, object_id=None, category=None)
               for i, k in legend.items()]  # fmt: skip
    src = bake.BakeSource(render_id="x" * 32, output_id="1", image="x.png", share=0)
    return bake.View(src, c, entries, img, depth, ids)


def nothing(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.full((len(u), 3), np.nan)  # marks texels no view saw


def texel_uv(b: bake.Baked) -> tuple[np.ndarray, np.ndarray]:
    u0, _, _, v1 = b.rect
    rows, cols = b.image.shape[:2]
    return np.meshgrid(u0 + (np.arange(cols) + 0.5) / b.texels_per_m,
                       v1 - (np.arange(rows) + 0.5) / b.texels_per_m)  # fmt: skip


def test_camera_matches_three_js():
    """Numbers from three.js r1xx for this camera (PerspectiveCamera.lookAt, Vector3.project),
    plan (x, y, z) -> three (x, z, y): pixel x, pixel y from the top, view depth."""
    c = cam((1.2, 0.7, 1.5), (3.1, 2.4, 1.1), 1328, 1024, 55)
    expected = {(2.5, 2.0, 0.3): (714.1646, 955.1953, 1.99946),
                (3.4, 1.1, 2.2): (16.2245, -34.9951, 1.77471),
                (1.9, 3.0, 1.0): (1245.9718, 593.8358, 2.10796)}  # fmt: skip
    k, rot, eye = bake.camera_matrices(c)
    for p, (x, y, z) in expected.items():
        h = k @ rot @ (np.array(p) - eye)
        assert (h[0] / h[2], h[1] / h[2], h[2]) == pytest.approx((x, y, z), abs=1e-3)


def test_homography_is_the_projection_of_the_plane(r):
    for key in SURFACES:
        for p in bake.planes(r, key):
            k, rot, eye = bake.camera_matrices(OBLIQUE)
            u = np.random.default_rng(0).uniform(p.rect[0], p.rect[2], 20)
            v = np.random.default_rng(1).uniform(p.rect[1], p.rect[3], 20)
            x = p.origin + u[:, None] * p.eu + v[:, None] * p.ev
            direct = (k @ rot @ (x - eye).T).T
            via_h = (bake.homography(p, OBLIQUE) @ np.stack([u, v, np.ones(20)])).T
            assert via_h == pytest.approx(direct, abs=1e-9)


def test_planes_follow_the_mesh_uvs(r):
    wall = bake.planes(r, "wall:top:a")[0]
    assert wall.rect == pytest.approx(
        (0.1, 0.0, 3.9, 2.6), abs=1e-6
    )  # inner face, mitred
    assert wall.origin[1] == pytest.approx(0.1) and wall.normal @ [0, 1, 0] == 1
    floor = bake.planes(r, "floor:r")[0]
    assert floor.rect == pytest.approx(
        (0, 0, 4, 3), abs=1e-6
    )  # centre lines: under the walls
    fronts = bake.planes(r, "builtin:k:front")
    assert len(fronts) == len(r.builtins["k"].modules)
    assert all(p.origin[1] == pytest.approx(0.1 + m.d) for p, m in
               zip(fronts, r.builtins["k"].modules, strict=True))  # fmt: skip
    assert min(p.rect[0] for p in fronts) == pytest.approx(0.6)
    assert max(p.rect[2] for p in fronts) == pytest.approx(3.0)


@pytest.mark.parametrize("key", SURFACES)
def test_reprojection_error_is_subpixel(r, key):
    """Each texel's baked colour decodes to the UV it was seen at; projected into the frontal
    view, that UV lands within a fraction of a pixel of the texel's own."""
    planes = bake.planes(r, key)
    b = bake.bake(
        planes, [view(r, FRONTAL), view(r, OBLIQUE)], nothing, key, device="cpu"
    )
    u, v = texel_uv(b)
    seen = ~np.isnan(b.image[..., 0])
    assert (
        seen.mean() > 0.3
    )  # floors: the box includes the strips under walls and units
    du, dv = decode(planes, b.image)
    err: list[np.ndarray] = []
    for p in planes:
        on = (
            seen
            & (u >= p.rect[0])
            & (u <= p.rect[2])
            & (v >= p.rect[1])
            & (v <= p.rect[3])
        )
        h = bake.homography(p, FRONTAL)
        true = h @ np.stack([u[on], v[on], np.ones(on.sum())])
        got = h @ np.stack([du[on], dv[on], np.ones(on.sum())])
        px, py = true[0] / true[2], true[1] / true[2]
        ok = (true[2] > 0.1) & (got[2] > 0)  # in front of the camera and in its image
        ok &= (px >= 0) & (px < FRONTAL.width) & (py >= 0) & (py < FRONTAL.height)
        err.append(
            np.linalg.norm(
                true[:2, ok] / true[2, ok] - got[:2, ok] / got[2, ok], axis=0
            )
        )
    px = np.concatenate(err)
    assert np.median(px) < 0.01 and px.max() < 0.05, (np.median(px), px.max())


@pytest.mark.parametrize(
    "key", [None, "wall:top:a"]
)  # the depth pass alone, and with ids
def test_occluded_texels_take_nothing_from_the_occluder(r, key):
    """A pillar between the frontal camera and the wall: those texels stay unseen from that view
    (never the pillar's colour) and are filled by a view that sees behind it."""
    z, x = np.array([0, 0, 1.0]), np.array([1.0, 0, 0])
    pillar = ("pillar", [bake.Plane(np.array([0, 1.4, 0.0]), x, z, np.array([0, 1.0, 0]),
                                    (1.7, 0.0, 2.3, 2.6))])  # fmt: skip

    def red(key, planes, u, v):
        return (
            np.tile([1.0, 0, 0], (len(u), 1))
            if key == "pillar"
            else uv_colour(key, planes, u, v)
        )

    wall = bake.planes(r, "wall:top:a")
    front = view(r, FRONTAL, red, [pillar])
    alone = bake.bake(wall, [front], nothing, key, device="cpu")
    u, v = texel_uv(alone)
    seen = ~np.isnan(alone.image[..., 0])
    assert not np.any(seen & (alone.image[..., 2] < 0.4))  # no pillar red anywhere
    behind = (u > 1.8) & (u < 2.2) & (v > 0.9) & (v < 1.2)  # straight behind it
    assert not seen[behind].any()

    both = bake.bake(
        wall, [front, view(r, OBLIQUE, red, [pillar])], nothing, key, device="cpu"
    )
    filled = behind & ~np.isnan(both.image[..., 0])
    assert filled.mean() > 0.5 * behind.mean()
    du, dv = decode(wall, both.image)
    assert np.abs(du[filled] - u[filled]).max() < 0.02
    assert np.abs(dv[filled] - v[filled]).max() < 0.02


def test_near_frontal_views_outweigh_grazing_ones(r):
    """Where both see the wall, the frontal view's colour wins; the grazing view counts for
    more where it is close and less oblique than where it looks along the wall."""

    def solid(rgb):
        return lambda key, planes, u, v: np.tile(rgb, (len(u), 1))

    wall = bake.planes(r, "wall:top:a")
    blue, green = (
        view(r, FRONTAL, solid([0, 0, 1.0])),
        view(r, GRAZING, solid([0, 1.0, 0])),
    )
    b = bake.bake(wall, [blue, green], nothing, device="cpu")
    both = np.ones(b.image.shape[:2], bool)
    for one in (blue, green):
        both &= ~np.isnan(bake.bake(wall, [one], nothing, device="cpu").image[..., 0])
    u, _ = texel_uv(b)
    far, near = (
        both & (u < 1.0),
        both & (u > 2.6),
    )  # the grazing camera stands at x = 3.8
    assert far.any() and near.any()
    assert np.median(b.image[..., 2][far]) > 0.9
    assert np.median(b.image[..., 1][near]) > 3 * np.median(b.image[..., 1][far])
    assert b.shares[0] > b.shares[1] and sum(b.shares) == pytest.approx(1)


def test_unseen_texels_fall_back_to_the_material_as_tiled(r, tmp_path, monkeypatch):
    monkeypatch.setenv("SCAENOGRAPHIA_DATA", str(tmp_path))
    pid = "d" * 32
    (project_dir(pid) / "tex").mkdir(parents=True)
    checker = np.array(
        [[[255, 0, 0], [0, 255, 0]], [[0, 0, 255], [255, 255, 255]]], np.uint8
    )
    Image.fromarray(checker).save(project_dir(pid) / "tex" / "c.png")
    m = Material(id="tile", name="tile", kind="pbr", base_color="#808080", licence="test",
                 source="test", uv_scale_m=0.5,
                 maps={"base_color": f"projects/{pid}/artifacts/tex/c.png"})  # fmt: skip
    # three.js flips textures: v = 0 is the image's bottom row; tiles repeat every 0.5 m.
    got = bake.fallback_texels(
        m, "#000000", np.array([0.1, 0.4, 0.1, 0.6]), np.array([0.1, 0.1, 0.4, 0.6])
    )
    assert got.tolist() == [[0, 0, 1], [1, 1, 1], [1, 0, 0], [0, 0, 1]]
    with pytest.raises(ValueError, match="outside its project"):
        texture_file(f"projects/{pid}/artifacts/../{'e' * 32}/x.png")

    wall = bake.planes(r, "wall:top:a")
    far = cam((2.0, 2.7, 1.4), (2.0, 0.0, 2.4), fov=20)  # sees the top of the wall only
    b = bake.bake(wall, [view(r, far)], lambda u, v: bake.fallback_texels(None, "#336699", u, v),
                  device="cpu")  # fmt: skip
    assert 0 < b.coverage < 0.5
    unseen = b.image[b.image.shape[0] - 1]  # the bottom row: nobody saw it
    assert unseen == pytest.approx(
        np.tile([0x33 / 255, 0x66 / 255, 0x99 / 255], (len(unseen), 1))
    )


@pytest.mark.skipif("not __import__('torch').cuda.is_available()")
def test_gpu_and_cpu_agree(r):
    wall = bake.planes(r, "wall:top:a")
    views = [view(r, FRONTAL), view(r, OBLIQUE)]
    cpu = bake.bake(wall, views, nothing, device="cpu")
    gpu = bake.bake(wall, views, nothing, device="cuda")
    assert np.allclose(np.nan_to_num(cpu.image), np.nan_to_num(gpu.image), atol=1e-4)


# --- the stage: passes and an approved output on disk, ops on the variant ------------------


def _ids(rgb: np.ndarray) -> bytes:
    """An id pass as the browser sends it: R + 256 G per pixel, uint16."""
    return (rgb[..., 0].astype("<u2") + 256 * rgb[..., 1].astype("<u2")).tobytes()


def _png(a: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(a.astype(np.uint8)).save(buf, "PNG")
    return buf.getvalue()


def add_render(root, variant_id: str, r, c: RenderCamera, approved: bool = True) -> str:
    """Passes (as the browser sends them) and one output image, the uv-coloured render."""
    img, depth, key_at = render(r, c)
    legend, id_map = id_pass(key_at)
    ids = np.zeros((*key_at.shape, 3), np.uint8)
    ids[..., 0], ids[..., 1] = id_map % 256, id_map // 256
    rid = uuid.uuid4().hex
    beauty = _png(img * 255)
    d = np.where(depth >= bake.BACKGROUND, 0, depth).astype("<f4").tobytes()
    save_passes(root, rid, variant_id, r, c, legend, None, beauty, _png(np.full_like(ids, 128)),
                _ids(ids), d)  # fmt: skip
    (root / "renders" / rid / "outputs" / "1.png").write_bytes(beauty)
    out = RenderOutput(
        id="1", render_id=rid, variant_id=variant_id, room_id="r",
        image=f"renders/{rid}/outputs/1.png", backend="test", model="test", seed=0, prompt="",
        negative_prompt="", strengths={}, lighting=None, extra_text="", reference=None,
        style_lock=None, approved=approved, created=datetime.now(UTC),
    )  # fmt: skip
    (root / "renders" / rid / "outputs" / "1.json").write_text(out.model_dump_json())
    return rid


@pytest.fixture
def project(tmp_path, monkeypatch, r):
    monkeypatch.setenv("SCAENOGRAPHIA_DATA", str(tmp_path))
    pid = uuid.uuid4().hex
    project_dir(pid).mkdir()
    variant_store.save_base(pid, room())
    vid = variant_store.create(pid, "Option A", 1).id
    variant_store.push(pid, vid, [KITCHEN])
    c = lambda e, t: cam(e, t, 1024, 768)  # passes must be a render size
    add_render(project_dir(pid), vid, r, c(FRONTAL.eye, FRONTAL.target))
    add_render(project_dir(pid), vid, r, c(OBLIQUE.eye, OBLIQUE.target))
    add_render(project_dir(pid), vid, r, c(GRAZING.eye, GRAZING.target), approved=False)
    return pid, vid


def test_stage_bakes_seen_surfaces_into_undoable_set_material_ops(project):
    from scaenographia.worker.stages import STAGES

    pid, vid = project
    before = resolve(room(), variant_store.get(pid, vid).ops)
    report = STAGES["bake_textures"](pid, {"variant_id": vid})
    assert report["renders"] == 2  # the unapproved one is left out
    assert set(SURFACES) <= set(report["baked"])
    v = variant_store.get(pid, vid)
    ops = v.ops[1:]  # after the kitchen
    assert len(ops) == len(report["baked"]) and all(
        isinstance(o, SetMaterial) for o in ops
    )

    after = resolve(room(), v.ops)
    mid = after.surfaces["wall:top:a"].material_id
    m = after.materials[mid]
    assert m.kind == "baked" and m.provenance is not None and m.uv_rect is not None
    assert m.provenance.surface == "wall:top:a"
    assert (
        m.provenance.fallback_material_id == before.surfaces["wall:top:a"].material_id
    )
    assert (
        m.provenance.fallback_material_id in after.materials
    )  # the viewer's materials mode
    assert {s.output_id for s in m.provenance.sources} == {"1"} and len(
        m.provenance.sources
    ) == 2
    assert m.provenance.coverage > 0.5

    # The saved texture decodes to its own UVs (8-bit: within a step of the pattern).
    tex = np.asarray(Image.open(texture_file(m.maps.base_color)).convert("RGB")) / 255
    wall = bake.planes(after, "wall:top:a")
    b = bake.Baked(tex, m.uv_rect, m.provenance.texels_per_m, 1, [])
    u, v = texel_uv(b)
    du, dv = decode(wall, tex)
    middle = (
        (u > 0.5) & (u < 0.6) & (v > 2.0) & (v < 2.4)
    )  # above the kitchen, seen by both
    assert np.abs(du[middle] - u[middle]).max() < 0.03
    assert np.abs(dv[middle] - v[middle]).max() < 0.03

    variant_store.undo(pid, vid)  # one op per surface: one undo takes it back
    last = ops[-1].surface
    undone = resolve(room(), variant_store.get(pid, vid).ops)
    assert undone.surfaces[last].material_id == before.surfaces[last].material_id

    again = STAGES["bake_textures"](
        pid, {"variant_id": vid, "surfaces": ["wall:top:a"]}
    )
    assert again["baked"] == ["wall:top:a"]
    rebaked = resolve(room(), variant_store.get(pid, vid).ops)
    prov = rebaked.materials[rebaked.surfaces["wall:top:a"].material_id].provenance
    assert (
        prov and prov.fallback_material_id == m.provenance.fallback_material_id
    )  # not nested


def test_stage_refuses_what_it_cannot_bake(project):
    pid, vid = project
    with pytest.raises(ValueError, match="not wall faces"):
        bake.bake_variant(pid, vid, surfaces=["object:sofa:body"], device="cpu")
    with pytest.raises(ValueError, match="no render output"):
        bake.bake_variant(pid, vid, outputs=["f" * 32 + "/1"], device="cpu")
    other = variant_store.create(pid, "Option B", 1).id
    with pytest.raises(ValueError, match="approve one first"):
        bake.bake_variant(pid, other, device="cpu")


def test_set_material_carries_its_material(r):
    m = Material(
        id="baked-x",
        name="x",
        kind="baked",
        base_color="#808080",
        licence="t",
        source="t",
    )
    s = room()
    SetMaterial(surface="wall:top:a", material_id="baked-x", material=m).apply(s)
    assert s.surface_materials["wall:top:a"] == "baked-x" and s.materials == [m]
    with pytest.raises(OpError, match="is not"):
        SetMaterial(surface="wall:top:a", material_id="other", material=m).apply(room())


def _glb_json(data: bytes) -> dict:
    (length,) = struct.unpack_from("<I", data, 12)
    return json.loads(data[20 : 20 + length])


def test_gltf_maps_a_baked_texture_once_unlit(project):
    pid, vid = project
    bake.bake_variant(
        pid, vid, surfaces=["wall:top:a", "builtin:k:front"], device="cpu"
    )
    r = resolve(room(), variant_store.get(pid, vid).ops)
    glb = to_glb(r, [])
    doc = _glb_json(glb)
    baked = [m for m in doc["materials"] if m["name"].startswith("baked-")]
    assert len(baked) == 2 and all(
        "KHR_materials_unlit" in m["extensions"] for m in baked
    )
    tex = doc["textures"][baked[0]["pbrMetallicRoughness"]["baseColorTexture"]["index"]]
    assert doc["samplers"][tex["sampler"]] == {"wrapS": 33071, "wrapT": 33071}
    binary = glb[20 + struct.unpack_from("<I", glb, 12)[0] + 8 :]
    names = {i: m["name"] for i, m in enumerate(doc["materials"])}
    for mesh in doc["meshes"]:
        for prim in mesh["primitives"]:
            if names.get(prim.get("material"), "").startswith("baked-"):
                acc = doc["accessors"][prim["attributes"]["TEXCOORD_0"]]
                bv = doc["bufferViews"][acc["bufferView"]]
                uv = np.frombuffer(binary, "<f4", acc["count"] * 2,
                                   bv.get("byteOffset", 0) + acc.get("byteOffset", 0))  # fmt: skip
                # Once over the face; the hidden mitre ends reach a wall thickness past it.
                assert uv.min() > -0.06 and uv.max() < 1.06, mesh["name"]
