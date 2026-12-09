"""One .glb per variant for Blender and Unity, built from the resolved scene (geometry/ meshes,
derived rooms, placed built-ins, lights) so no client re-implements geometry.

House > Room <id> > {<id>.Walls, <id>.Floor, <id>.Ceiling, <id>.Objects, <id>.Lights}; walls,
objects and lights are named wall.<id>, object.<id>, builtin.<id>, light.<id>. A wall goes to the
room its a face looks into (else its b face); anything in no room goes under "Outside". Saved
views become cameras under House. PBR metallic-roughness materials, UVs in metres over each
material's uv_scale_m, KHR_lights_punctual, and a lightmap UV set (TEXCOORD_1, xatlas) on walls,
floors, ceilings and built-ins.
"""

import io
import json
import math
import struct
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from typing import Any

import manifold3d
import numpy as np
import trimesh
import xatlas
from PIL import Image
from trimesh.visual.material import PBRMaterial

from scaenographia.design.variants import SavedView
from scaenographia.geometry.meshes import wall_parts
from scaenographia.objects.catalog import ROOT, CatalogItem, find_category, load_catalog
from scaenographia.scene.models import Material
from scaenographia.scene.resolved import ResolvedLight, ResolvedScene
from scaenographia.styling.colour import hex_to_rgb
from scaenographia.styling.library import texture_file
from scaenographia.styling.lighting import ceiling_height

# The 3D view's colours for surfaces no style reaches (web/src/design/View3D.tsx).
WALL, FLOOR, CEILING = "#ece8e0", "#c4ab88", "#f6f4ef"
FRONT, TOP, OBJECT = "#f2efe9", "#9a9a96", "#8aa4c0"
TOP_SLAB = 0.03  # a base unit's worktop, as in the 3D view
UV = Callable[[np.ndarray], np.ndarray]


def _same(uv: np.ndarray) -> np.ndarray:
    return uv


OUTSIDE = "Outside"

Json = dict[str, Any]


@dataclass
class Prim:
    """Indexed triangles in glTF axes; uv in metres (or the model's own), one material."""

    pos: np.ndarray
    nrm: np.ndarray
    uv: np.ndarray
    faces: np.ndarray
    material: int


def _linear(h: str) -> list[float]:
    """sRGB hex -> linear RGB, as glTF factors are."""
    c = np.asarray(hex_to_rgb(h), dtype=np.float64) / 255
    return (
        np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
        .round(6)
        .tolist()
    )


def _flat(tri: np.ndarray, uv: np.ndarray, material: int) -> Prim:
    """Unindexed triangles (n*3, 3) -> a flat-shaded Prim, welded where position, normal and uv
    agree, so a plane is one chart for the lightmap atlas."""
    t = tri.reshape(-1, 3, 3)
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    nrm = np.repeat(n, 3, axis=0)
    rows = np.concatenate([tri, nrm, uv], axis=1).round(5)
    _, first, inv = np.unique(rows, axis=0, return_index=True, return_inverse=True)
    return Prim(tri[first], nrm[first], uv[first], inv.reshape(-1, 3), material)


def _planar_uv(pts: np.ndarray, nrm: np.ndarray) -> np.ndarray:
    """Box-projected UVs in metres from each point's dominant normal axis."""
    pick = np.array([[2, 1], [0, 2], [0, 1]])[
        np.abs(nrm).argmax(axis=1)
    ]  # x: (z, y); y: (x, z); z: (x, y)
    return np.take_along_axis(pts, pick, axis=1)


def _yaw(deg: float) -> list[float]:
    """Quaternion (x, y, z, w) for the plan's CCW yaw: about glTF's y axis that is -yaw."""
    a = math.radians(-deg) / 2
    return [0.0, math.sin(a), 0.0, math.cos(a)]


def _rot_y(p: np.ndarray, deg: float) -> np.ndarray:
    a = math.radians(-deg)
    c, s = math.cos(a), math.sin(a)
    return p @ np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])


def _box(
    w: float, h: float, d: float, at: tuple[float, float, float], yaw: float
) -> tuple[np.ndarray, np.ndarray]:
    """A w x h x d box centred at local `at`, turned by yaw: unindexed triangles and UVs."""
    b = trimesh.creation.box(extents=(w, h, d))
    tri = (b.vertices[b.faces] + np.asarray(at)).reshape(-1, 3)
    uv = _planar_uv(tri, np.repeat(np.asarray(b.face_normals), 3, axis=0))
    return _rot_y(tri, yaw), uv


@cache
def _model(
    glb: str,
) -> tuple[
    list[
        tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray, PBRMaterial | None]
    ],
    np.ndarray,
]:
    """A catalogue GLB's meshes (positions, normals, uv, faces, material) and its bounds."""
    scene = trimesh.load(ROOT / glb, force="scene")
    out: list[
        tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray, PBRMaterial | None]
    ] = []
    for g in scene.dump():
        vis = g.visual
        uv = getattr(vis, "uv", None)
        mat = getattr(vis, "material", None)
        if mat is not None and not isinstance(mat, PBRMaterial):
            mat = mat.to_pbr()
        out.append(
            (
                np.asarray(g.vertices),
                np.asarray(g.vertex_normals),
                None if uv is None else np.asarray(uv),
                np.asarray(g.faces),
                mat,
            )
        )
    return out, np.asarray(scene.bounds)


class _Glb:
    def __init__(self, library: dict[str, Material]) -> None:
        self.library = library
        self.bin = bytearray()
        self.doc: Json = {
            "asset": {"version": "2.0", "generator": "scaenographia"},
            "scene": 0, "scenes": [{"name": "House", "nodes": []}], "nodes": [], "meshes": [],
            "materials": [], "accessors": [], "bufferViews": [], "buffers": [],
            "images": [], "textures": [], "samplers": [{"wrapS": 10497, "wrapT": 10497}, {"wrapS": 33071, "wrapT": 33071}],
            "cameras": [], "extensionsUsed": [],
        }  # fmt: skip
        self._materials: dict[str, int] = {}
        self._images: dict[str, int] = {}

    # buffers
    def _view(self, data: bytes, target: int | None = None) -> int:
        self.bin += b"\0" * (-len(self.bin) % 4)
        view: Json = {"buffer": 0, "byteOffset": len(self.bin), "byteLength": len(data)}
        if target:
            view["target"] = target
        self.bin += data
        self.doc["bufferViews"].append(view)
        return len(self.doc["bufferViews"]) - 1

    def _accessor(self, a: np.ndarray, kind: str, index: bool = False) -> int:
        a = np.ascontiguousarray(a, dtype=np.uint32 if index else np.float32)
        acc: Json = {
            "bufferView": self._view(a.tobytes(), 34963 if index else 34962),
            "componentType": 5125 if index else 5126, "count": len(a.reshape(-1) if index else a), "type": kind,
        }  # fmt: skip
        if kind == "VEC3" and not index:
            acc["min"], acc["max"] = a.min(axis=0).tolist(), a.max(axis=0).tolist()
        self.doc["accessors"].append(acc)
        return len(self.doc["accessors"]) - 1

    # textures and materials
    def _texture(
        self,
        key: str,
        data: bytes | None = None,
        mime: str = "image/png",
        sampler: int = 0,
    ) -> int:
        if key not in self._images:
            if data is None:
                path = texture_file(key)
                data, mime = (
                    path.read_bytes(),
                    "image/jpeg"
                    if path.suffix.lower() in (".jpg", ".jpeg")
                    else "image/png",
                )
                if path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                    data, mime = _png(Image.open(path)), "image/png"
            self.doc["images"].append(
                {"bufferView": self._view(data), "mimeType": mime}
            )
            self.doc["textures"].append(
                {"source": len(self.doc["images"]) - 1, "sampler": sampler}
            )
            self._images[key] = len(self.doc["textures"]) - 1
        return self._images[key]

    def _add_material(self, key: str, m: Json) -> int:
        if key not in self._materials:
            self.doc["materials"].append(m)
            self._materials[key] = len(self.doc["materials"]) - 1
        return self._materials[key]

    def colour(self, h: str) -> int:
        return self._add_material(f"colour:{h}", {"name": f"colour {h}", "pbrMetallicRoughness": {
            "baseColorFactor": [*_linear(h), 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.8}})  # fmt: skip

    def material(self, mid: str | None, fallback: str) -> tuple[int, UV]:
        """A library material (or the fallback colour) and what turns the surface's UVs in
        metres into its texture coordinates: repeating every uv_scale_m, or for a baked
        texture its UV rectangle once (glTF's v runs down the image)."""
        m = self.library.get(mid) if mid else None
        if m is None:
            return self.colour(fallback), _same
        if m.kind == "baked" and m.uv_rect and m.maps.base_color:
            u0, v0, u1, v1 = m.uv_rect

            def rect(uv: np.ndarray) -> np.ndarray:
                return np.column_stack(
                    [(uv[:, 0] - u0) / (u1 - u0), (v1 - uv[:, 1]) / (v1 - v0)]
                )

            if mid not in self._materials:
                tex = self._texture(m.maps.base_color, sampler=1)  # clamped
                self._add_material(m.id, {
                    "name": m.id, "extensions": {"KHR_materials_unlit": {}},  # lighting is baked in
                    "pbrMetallicRoughness": {"baseColorTexture": {"index": tex},
                                             "metallicFactor": 0.0, "roughnessFactor": 1.0}})  # fmt: skip
                if "KHR_materials_unlit" not in self.doc["extensionsUsed"]:
                    self.doc["extensionsUsed"].append("KHR_materials_unlit")
            return self._materials[m.id], rect
        scale = m.uv_scale_m

        def tile(uv: np.ndarray) -> np.ndarray:
            return uv / scale

        if mid in self._materials:
            return self._materials[mid], tile
        maps = m.maps
        pbr: Json = {"metallicFactor": m.metalness, "roughnessFactor": m.roughness}
        if maps.base_color:
            pbr["baseColorTexture"] = {"index": self._texture(maps.base_color)}
        else:
            pbr["baseColorFactor"] = [*_linear(m.base_color), 1.0]
        if maps.roughness or maps.metalness:
            pbr["metallicRoughnessTexture"] = {
                "index": self._texture(f"mr:{m.id}", _metal_rough(m))
            }
            pbr["metallicFactor"] = pbr["roughnessFactor"] = 1.0
        out: Json = {"name": m.id, "pbrMetallicRoughness": pbr}
        if maps.normal:
            out["normalTexture"] = {"index": self._texture(maps.normal)}
        if maps.ao:
            out["occlusionTexture"] = {"index": self._texture(maps.ao)}
        return self._add_material(m.id, out), tile

    def model_material(self, key: str, m: PBRMaterial | None) -> int:
        """A catalogue model's own material. shortcut: base colour, metal-rough and normal maps
        only (no emissive or occlusion); add them if a catalogue model needs them."""
        if m is None:
            return self.colour(OBJECT)
        if key in self._materials:
            return self._materials[key]
        f = m.baseColorFactor
        pbr: Json = {
            "baseColorFactor": (np.asarray(f, dtype=np.float64) / 255).round(6).tolist() if f is not None else [1.0] * 4,
            "metallicFactor": float(m.metallicFactor if m.metallicFactor is not None else 1.0),
            "roughnessFactor": float(m.roughnessFactor if m.roughnessFactor is not None else 1.0),
        }  # fmt: skip
        if m.baseColorTexture is not None:
            pbr["baseColorTexture"] = {
                "index": self._texture(f"{key}:base", _png(m.baseColorTexture))
            }
        if m.metallicRoughnessTexture is not None:
            pbr["metallicRoughnessTexture"] = {
                "index": self._texture(f"{key}:mr", _png(m.metallicRoughnessTexture))
            }
        out: Json = {"name": m.name or key, "pbrMetallicRoughness": pbr}
        if m.normalTexture is not None:
            out["normalTexture"] = {
                "index": self._texture(f"{key}:normal", _png(m.normalTexture))
            }
        return self._add_material(key, out)

    # meshes and nodes
    def mesh(self, name: str, prims: list[Prim], lightmap: bool = False) -> int:
        uv2: list[np.ndarray | None] = [None] * len(prims)
        if lightmap:
            offsets = np.cumsum([0] + [len(p.pos) for p in prims])
            pos = np.concatenate([p.pos for p in prims]).astype(np.float32)
            faces = np.concatenate(
                [p.faces + o for p, o in zip(prims, offsets)]
            ).astype(np.uint32)
            vmap, idx, atlas = xatlas.parametrize(pos, faces)  # keeps the face order
            start = 0
            for i, p in enumerate(prims):
                part = idx[start : start + len(p.faces)]
                start += len(p.faces)
                used, inv = np.unique(part, return_inverse=True)
                src = vmap[used] - offsets[i]
                prims[i] = Prim(
                    p.pos[src], p.nrm[src], p.uv[src], inv.reshape(-1, 3), p.material
                )
                uv2[i] = atlas[used]
        out: list[Json] = []
        for p, lm in zip(prims, uv2):
            attrs = {"POSITION": self._accessor(p.pos, "VEC3"), "NORMAL": self._accessor(p.nrm, "VEC3"),
                     "TEXCOORD_0": self._accessor(p.uv, "VEC2")}  # fmt: skip
            if lm is not None:
                attrs["TEXCOORD_1"] = self._accessor(lm, "VEC2")
            out.append(
                {
                    "attributes": attrs,
                    "indices": self._accessor(p.faces, "SCALAR", index=True),
                    "material": p.material,
                }
            )
        self.doc["meshes"].append({"name": name, "primitives": out})
        return len(self.doc["meshes"]) - 1

    def points(self, name: str, pos: np.ndarray, rgb: np.ndarray) -> int:
        """A point cloud (glTF mode 0), vertex-coloured and unlit."""
        mat = self._add_material(
            "reference:points",
            {"name": "reference:points", "extensions": {"KHR_materials_unlit": {}},
             "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1]}},
        )  # fmt: skip
        if "KHR_materials_unlit" not in self.doc["extensionsUsed"]:
            self.doc["extensionsUsed"].append("KHR_materials_unlit")
        attrs = {
            "POSITION": self._accessor(pos, "VEC3"),
            "COLOR_0": self._accessor(rgb / 255.0, "VEC3"),
        }
        self.doc["meshes"].append(
            {
                "name": name,
                "primitives": [{"attributes": attrs, "mode": 0, "material": mat}],
            }
        )
        return len(self.doc["meshes"]) - 1

    def node(self, name: str, parent: int | None = None, **kw: Any) -> int:
        self.doc["nodes"].append({"name": name, **kw})
        i = len(self.doc["nodes"]) - 1
        if parent is None:
            self.doc["scenes"][0]["nodes"].append(i)
        else:
            self.doc["nodes"][parent].setdefault("children", []).append(i)
        return i

    def glb(self) -> bytes:
        self.bin += b"\0" * (-len(self.bin) % 4)
        self.doc["buffers"] = [{"byteLength": len(self.bin)}]
        doc = {k: v for k, v in self.doc.items() if v != []}
        text = json.dumps(doc, separators=(",", ":")).encode()
        text += b" " * (-len(text) % 4)
        chunks = (
            struct.pack("<I4s", len(text), b"JSON")
            + text
            + struct.pack("<I4s", len(self.bin), b"BIN\0")
            + self.bin
        )
        return struct.pack("<4sII", b"glTF", 2, 12 + len(chunks)) + chunks


def _png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _metal_rough(m: Material) -> bytes:
    """glTF's packed metallic-roughness texture: roughness in G, metalness in B."""
    maps = m.maps
    first = maps.roughness or maps.metalness
    assert first is not None
    size = Image.open(ROOT / first).size

    def channel(path: str | None, value: float) -> Image.Image:
        if path is None:
            return Image.new("L", size, round(value * 255))
        return Image.open(ROOT / path).convert("L").resize(size)

    rough, metal = (
        channel(maps.roughness, m.roughness),
        channel(maps.metalness, m.metalness),
    )
    return _png(Image.merge("RGB", (Image.new("L", size, 255), rough, metal)))


def _light(gl: _Glb, light: ResolvedLight) -> int:
    """KHR_lights_punctual: downlights are spots aiming down, the rest points; lumens -> candela.
    shortcut: strips export as a point at their middle (the extension has no area lights);
    switch to an emissive mesh if strips matter in the exports."""
    lights: list[Json] = gl.doc.setdefault("extensions", {}).setdefault(
        "KHR_lights_punctual", {"lights": []}
    )["lights"]
    out: Json = {"name": light.kind, "color": _linear(light.colour)}
    if light.kind == "downlight":
        outer = min(math.radians(light.beam_deg) / 2, math.pi / 2)
        out |= {"type": "spot", "intensity": light.lumens / (2 * math.pi * (1 - math.cos(outer))),
                "spot": {"innerConeAngle": outer * 0.8, "outerConeAngle": outer}}  # fmt: skip
    else:
        out |= {"type": "point", "intensity": light.lumens / (4 * math.pi)}
    lights.append(out)
    return len(lights) - 1


def _look_at(view: SavedView) -> list[float]:
    """Quaternion (x, y, z, w) turning a glTF camera (looking down -z) from eye to target."""
    eye = np.array([view.eye[0], view.eye[2], view.eye[1]])
    target = np.array([view.target[0], view.target[2], view.target[1]])
    z = eye - target
    z /= np.linalg.norm(z) or 1.0
    up = np.array([0.0, 1.0, 0.0]) if abs(z[1]) < 0.999 else np.array([0.0, 0.0, -1.0])
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    m = np.eye(4)
    m[:3, :3] = np.stack([x, np.cross(z, x), z], axis=1)
    w, *xyz = trimesh.transformations.quaternion_from_matrix(m)
    return [*map(float, xyz), float(w)]


def _object_prims(
    gl: _Glb,
    item: CatalogItem | None,
    key: str,
    dims: tuple[float, float, float],
    override: str | None,
) -> list[Prim]:
    """The model stretched to the object's box (w along x, h up, d along z), bottom centre at the
    origin, as the 3D view does; a plain box when there is no model."""
    w, d, h = dims
    if item is None or not (ROOT / item.glb).exists():
        mat, tex = gl.material(override, OBJECT)
        tri, uv = _box(w, h, d, (0, h / 2, 0), 0)
        return [_flat(tri, tex(uv), mat)]
    parts, (lo, hi) = _model(item.glb)
    size = hi - lo
    s = np.array([w, h, d]) / np.where(size > 1e-6, size, 1)
    origin = np.array([(lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2])
    out: list[Prim] = []
    for i, (pos, nrm, uv, faces, m) in enumerate(parts):
        p = (pos - origin) * s
        n = nrm / s
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        mat = (
            gl.material(override, OBJECT)[0]
            if override
            else gl.model_material(f"{item.glb}#{i}", m)
        )
        out.append(Prim(p, n, uv if uv is not None else _planar_uv(p, n), faces, mat))
    return out


def to_glb(
    r: ResolvedScene,
    views: list[SavedView],
    cloud: tuple[np.ndarray, np.ndarray] | None = None,
) -> bytes:
    """cloud: (xyz in plan coordinates with z up, rgb uint8), e.g. the registered survey points,
    added as Reference > reference.points."""
    scene = r.scene
    gl = _Glb(r.materials)
    surf = {k: s.material_id for k, s in r.surfaces.items()}

    def mat(key: str, fallback: str) -> tuple[int, UV]:
        return gl.material(surf.get(key), fallback)

    house = gl.node("House")
    groups: dict[str, dict[str, int]] = {}

    def group(room_id: str | None, part: str) -> int:
        rid = room_id if room_id in known else OUTSIDE
        if rid not in groups:
            node = gl.node(f"Room {rid}" if rid != OUTSIDE else OUTSIDE, house)
            groups[rid] = {
                p: gl.node(f"{rid}.{p}", node)
                for p in ("Walls", "Floor", "Ceiling", "Objects", "Lights")
            }
        return groups[rid][part]

    known = {x.id for x in r.rooms}
    for room in r.rooms:
        group(room.id, "Walls")
        if room.polygon is None:
            continue
        rings = [
            np.asarray(room.polygon.exterior),
            *map(np.asarray, room.polygon.holes),
        ]
        flat = np.concatenate(rings)
        tris = np.asarray(manifold3d.triangulate(rings))
        ceiling = ceiling_height(scene, room)
        for part, z, order, fallback in (
            ("Floor", 0.0, [2, 1, 0], FLOOR),
            ("Ceiling", ceiling, [0, 1, 2], CEILING),
        ):
            m, tex = mat(f"{part.lower()}:{room.id}", fallback)
            p2 = flat[tris[:, order]].reshape(
                -1, 2
            )  # plan CCW faces down in glTF: floors flip
            tri = np.column_stack([p2[:, 0], np.full(len(p2), z), p2[:, 1]])
            gl.doc["nodes"][group(room.id, part)]["mesh"] = gl.mesh(
                f"{room.id}.{part}", [_flat(tri, tex(p2), m)], lightmap=True
            )

    for wm in r.meshes:
        prims: list[Prim] = []
        for face, (tri, uv) in wall_parts(wm).items():
            m, tex = (
                (gl.colour(WALL), _same)
                if face == "edge"
                else mat(f"wall:{wm.wall_id}:{face}", WALL)
            )
            prims.append(_flat(tri, tex(uv), m))
        a, b = (
            r.surfaces.get(f"wall:{wm.wall_id}:a"),
            r.surfaces.get(f"wall:{wm.wall_id}:b"),
        )
        rid = (a and a.room_id) or (b and b.room_id)
        gl.node(
            f"wall.{wm.wall_id}",
            group(rid, "Walls"),
            mesh=gl.mesh(f"wall.{wm.wall_id}", prims, lightmap=True),
        )

    for bid, b in r.builtins.items():
        front, fs = mat(f"builtin:{bid}:front", FRONT)
        top, ts = mat(f"builtin:{bid}:top", TOP)
        baked = r.materials.get(surf.get(f"builtin:{bid}:front") or "")
        prov = baked.provenance if baked and baked.kind == "baked" else None
        # A baked front covers the module faces facing the room; the rest keep what it had.
        sides, ss = mat(prov.fallback_material_id or "", FRONT) if prov else (front, fs)
        fronts: list[tuple[np.ndarray, np.ndarray]] = []
        rest: list[tuple[np.ndarray, np.ndarray]] = []
        tops: list[tuple[np.ndarray, np.ndarray]] = []
        for mod in b.modules:
            slab = mod.z == 0 and mod.h < 1.2
            body = mod.h - TOP_SLAB if slab else mod.h
            at = np.array([mod.x, mod.z, mod.y])
            tri, uv = _box(mod.w, body, mod.d, (0, body / 2, 0), mod.yaw)
            if prov is None:
                fronts.append((tri + at, fs(uv)))
            else:
                c, s = math.cos(math.radians(mod.yaw)), math.sin(math.radians(mod.yaw))
                t3 = tri.reshape(-1, 3, 3)
                n = np.cross(t3[:, 1] - t3[:, 0], t3[:, 2] - t3[:, 0])
                facing = np.repeat(
                    n @ np.array([-s, 0.0, c]) > 1e-9, 3
                )  # plan (-s, c), glTF axes
                run_uv = uv + np.array(
                    [mod.x * c + mod.y * s, mod.z]
                )  # as render/bake.planes
                fronts.append((tri[facing] + at, fs(run_uv[facing])))
                rest.append((tri[~facing] + at, ss(uv[~facing])))
            if slab:
                tri, uv = _box(
                    mod.w,
                    TOP_SLAB,
                    mod.d + 0.02,
                    (0, mod.h - TOP_SLAB / 2, 0.01),
                    mod.yaw,
                )
                tops.append((tri + at, ts(uv)))
        prims = [_flat(np.concatenate([t for t, _ in xs]), np.concatenate([u for _, u in xs]), m)
                 for xs, m in ((fronts, front), (rest, sides), (tops, top)) if xs]  # fmt: skip
        gl.node(
            f"builtin.{bid}",
            group(b.room_id, "Objects"),
            mesh=gl.mesh(f"builtin.{bid}", prims, lightmap=True),
        )

    catalog = load_catalog()
    for obj in scene.objects:
        pose = r.poses.get(obj.id)
        if pose is None:
            continue  # unresolvable: flagged in r.warnings, nothing to place
        found = (
            (obj.asset_id, catalog[obj.asset_id])
            if obj.asset_id in catalog
            else find_category(catalog, obj.category)
        )
        prims = _object_prims(
            gl,
            found and found[1],
            obj.id,
            (obj.dims.w, obj.dims.d, obj.dims.h),
            surf.get(f"object:{obj.id}:body"),
        )
        gl.node(f"object.{obj.id}", group(obj.anchor.room_id, "Objects"), mesh=gl.mesh(f"object.{obj.id}", prims),
                translation=[pose.x, 0.0, pose.y], rotation=_yaw(pose.yaw), extras={"category": obj.category})  # fmt: skip

    for lid, light in r.lights.items():
        node: Json = {
            "translation": [light.x, light.z, light.y],
            "extensions": {"KHR_lights_punctual": {"light": _light(gl, light)}},
        }
        if light.kind == "downlight":
            node["rotation"] = [
                -math.sqrt(0.5),
                0.0,
                0.0,
                math.sqrt(0.5),
            ]  # spots aim down -z: turn it to -y
        gl.node(f"light.{lid}", group(light.room_id, "Lights"), **node)
    if r.lights:
        gl.doc["extensionsUsed"].append("KHR_lights_punctual")

    for v in views:
        gl.doc["cameras"].append({"name": v.name, "type": "perspective",
                                  "perspective": {"yfov": math.radians(v.fov_deg), "znear": 0.05, "zfar": 200.0}})  # fmt: skip
        gl.node(f"camera.{v.name}", house, camera=len(gl.doc["cameras"]) - 1,
                translation=[v.eye[0], v.eye[2], v.eye[1]], rotation=_look_at(v))  # fmt: skip
    if cloud is not None and len(cloud[0]):
        xyz, rgb = cloud
        ref = gl.node("Reference")
        gl.node(
            "reference.points",
            ref,
            mesh=gl.points("reference.points", xyz[:, [0, 2, 1]], rgb),
        )
    return gl.glb()
