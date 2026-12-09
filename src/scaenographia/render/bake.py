"""Bake approved renders into planar textures: wall faces, floors and built-in fronts.

A planar surface is one or more planes sharing a UV frame in metres, the same UVs its mesh has:
a wall face is (along the wall from end a, height), a floor is plan (x, y), a built-in run's front
is (along the run, height), one plane per module. For each approved render, a plane's
homography H = K R [e_u  e_v  origin - eye] takes its UV to the render's pixels, and the third
row of H is the view depth there. A texel takes a render's colour where the render's depth pass
agrees with that depth (nothing stands in front), weighted by cos(view angle)^2 / distance^2.
Texels no render sees take the surface's previous material, tiled as the 3D view shows it.

The result is a "baked" Material (texture over a UV rectangle, with provenance) that one
set_material op puts on the surface, so it is undone like any edit. torch runs it on the GPU when
there is one; the tests run the same code on the CPU.
"""

import hashlib
import math
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from PIL import Image

from scaenographia import variant_store
from scaenographia.design.ops import SetMaterial
from scaenographia.design.variants import resolve
from scaenographia.export.gltf import FLOOR, FRONT, TOP_SLAB, WALL
from scaenographia.geometry.meshes import wall_parts
from scaenographia.render.passes import (
    LegendEntry,
    RenderCamera,
    RenderOutput,
    RenderPasses,
    list_renders,
)
from scaenographia.scene.models import (
    BakeProvenance,
    BakeSource,
    Material,
    MaterialMaps,
)
from scaenographia.scene.resolved import ResolvedScene
from scaenographia.storage import project_dir
from scaenographia.styling.colour import hex_to_rgb, rgb_to_hex
from scaenographia.styling.library import texture_file

TEXELS_PER_M = 128  # 8 mm texels
MAX_SIDE = 4096
DEPTH_TOL, DEPTH_REL = (
    0.03,
    0.01,
)  # metres, plus this share of the depth: still the same surface
MIN_COS = 0.05  # views more grazing than this are skipped
MIN_COVERAGE = 0.05  # a surface seen on less than this is left alone
BACKGROUND = 1e6  # depth where the pass saw nothing
FALLBACK_COLOUR = {"wall": WALL, "floor": FLOOR, "builtin": FRONT}  # as the 3D view

Rect = tuple[float, float, float, float]


@dataclass(frozen=True)
class Plane:
    """origin: the plan point (z up) at UV (0, 0); e_u, e_v: unit UV axes; normal: the side the
    surface is seen from; rect: (u0, v0, u1, v1), the part of the UV frame this plane covers."""

    origin: np.ndarray
    eu: np.ndarray
    ev: np.ndarray
    normal: np.ndarray
    rect: Rect


@dataclass(frozen=True)
class View:
    """One approved render: its camera, image (h, w, 3) in 0..1, depth (h, w) in metres and the
    id pass (h, w) whose ids the legend names (None: no id check)."""

    source: BakeSource
    camera: RenderCamera
    legend: list[LegendEntry]
    image: np.ndarray
    depth: np.ndarray
    ids: np.ndarray | None = None


@dataclass(frozen=True)
class Baked:
    image: np.ndarray  # (rows, cols, 3) float in 0..1, row 0 at v1
    rect: Rect
    texels_per_m: float
    coverage: float  # share of the surface's texels some view saw
    shares: list[float]  # each view's share of the blended weight


def is_planar(key: str) -> bool:
    kind, _, rest = key.partition(":")
    return (
        (kind == "wall" and rest.endswith((":a", ":b")))
        or kind == "floor"
        or (kind == "builtin" and rest.endswith(":front"))
    )


def planes(r: ResolvedScene, key: str) -> list[Plane]:
    """The planes of a surface in its mesh's UV frame; [] if it has no geometry."""
    kind, ref, *rest = key.split(":")
    up = np.array([0.0, 0.0, 1.0])
    if kind == "wall" and rest in (["a"], ["b"]):
        mesh = next((m for m in r.meshes if m.wall_id == ref), None)
        part = wall_parts(mesh).get(rest[0]) if mesh else None
        if mesh is None or part is None:
            return []
        verts, uv = part
        a = np.array([*mesh.a, 0.0])
        u = np.array([mesh.b[0] - mesh.a[0], mesh.b[1] - mesh.a[1], 0.0])
        u /= np.linalg.norm(u)
        left = np.array([-u[1], u[0], 0.0])
        tri = verts[:, [0, 2, 1]].reshape(-1, 3, 3)  # glTF (x, up, y) -> plan
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        flat = np.abs(n @ left) > 0.99 * np.linalg.norm(
            n, axis=1
        )  # not the hidden mitres
        if not flat.any():
            return []
        across = float(np.median((tri[flat].reshape(-1, 3) - a) @ left))
        face_uv = uv.reshape(-1, 3, 2)[flat].reshape(-1, 2)
        rect = (*map(float, face_uv.min(axis=0)), *map(float, face_uv.max(axis=0)))
        normal = left if rest[0] == "a" else -left
        return [Plane(a + left * across, u, up, normal, rect)]  # type: ignore[arg-type]
    if kind == "floor":
        room = next((x for x in r.rooms if x.id == ref and x.polygon), None)
        if room is None or room.polygon is None:
            return []
        xy = np.asarray(room.polygon.exterior, dtype=float)
        rect = (*map(float, xy.min(axis=0)), *map(float, xy.max(axis=0)))
        x, y = np.eye(3)[0], np.eye(3)[1]
        # shortcut: the floor's bounding box counts as the surface for coverage, so an L-shaped
        # room reads as less covered than it is; mask by the polygon if that skips real floors.
        return [Plane(np.zeros(3), x, y, up, rect)]  # type: ignore[arg-type]
    if kind == "builtin" and rest == ["front"] and ref in r.builtins:
        out: list[Plane] = []
        for m in r.builtins[ref].modules:
            c, s = math.cos(math.radians(m.yaw)), math.sin(math.radians(m.yaw))
            eu, n = (
                np.array([c, s, 0.0]),
                np.array([-s, c, 0.0]),
            )  # front faces rotated +y
            body = m.h - TOP_SLAB if m.z == 0 and m.h < 1.2 else m.h  # as the 3D view
            uc = m.x * c + m.y * s
            front = np.array([m.x, m.y, 0.0]) + n * m.d / 2
            out.append(
                Plane(
                    front - eu * uc,
                    eu,
                    up,
                    n,
                    (uc - m.w / 2, m.z, uc + m.w / 2, m.z + body),
                )
            )
        return out
    return []


def camera_matrices(c: RenderCamera) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """K, R (plan -> camera rows: right, up, forward) and the eye of the 3D view's camera: three.js
    looking from eye to target with plan z up. Pixels count from the top left, rows down."""
    eye = np.asarray(c.eye, dtype=float)
    fwd = np.asarray(c.target, dtype=float) - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross([0.0, 0.0, 1.0], fwd)  # up x forward: plan -> three.js is a mirror
    if np.linalg.norm(right) < 1e-9:  # looking straight up or down
        right = np.array([1.0, 0.0, 0.0])
    right /= np.linalg.norm(right)
    f = c.height / 2 / math.tan(math.radians(c.fov_deg) / 2)
    k = np.array([[f, 0.0, c.width / 2], [0.0, -f, c.height / 2], [0.0, 0.0, 1.0]])
    return k, np.stack([right, np.cross(fwd, right), fwd]), eye


def homography(plane: Plane, c: RenderCamera) -> np.ndarray:
    """H: (u, v, 1) on the plane -> homogeneous pixel (x w, y w, w), w being the view depth."""
    k, rot, eye = camera_matrices(c)
    return k @ rot @ np.column_stack([plane.eu, plane.ev, plane.origin - eye])


def load_view(root: Path, passes: RenderPasses, out: RenderOutput) -> View:
    c = passes.camera
    img = Image.open(root / out.image).convert("RGB")
    if img.size != (c.width, c.height):
        img = img.resize((c.width, c.height), Image.Resampling.BICUBIC)
    d16 = np.asarray(Image.open(root / "renders" / passes.id / "depth.png")).astype(
        float
    )
    depth = np.where(d16 >= 65535, BACKGROUND, c.near + d16 / 65535 * (c.far - c.near))
    source = BakeSource(
        render_id=passes.id, output_id=out.id, image=out.image, share=0.0
    )
    rgb = np.asarray(
        Image.open(root / "renders" / passes.id / "ids.png").convert("RGB")
    )
    ids = rgb[..., 0].astype(np.int32) + 256 * rgb[..., 1]
    return View(
        source, c, passes.legend, np.asarray(img, dtype=float) / 255, depth, ids
    )


def fallback_texels(
    m: Material | None, colour: str, u: np.ndarray, v: np.ndarray
) -> np.ndarray:
    """(n, 3) in 0..1: the material as the 3D view tiles it (its base-colour map repeating every
    uv_scale_m, image row 0 at the top), else its colour, else `colour`."""
    if m is not None and m.maps.base_color:
        tex = np.asarray(Image.open(texture_file(m.maps.base_color)).convert("RGB"))
        h, w = tex.shape[:2]
        tu, tv = np.mod(u / m.uv_scale_m, 1), np.mod(v / m.uv_scale_m, 1)
        rows = np.minimum(((1 - tv) * h).astype(int), h - 1)
        cols = np.minimum((tu * w).astype(int), w - 1)
        return tex[rows, cols].astype(float) / 255
    rgb = np.array(hex_to_rgb(m.base_color if m else colour), dtype=float) / 255
    return np.broadcast_to(rgb, (len(u), 3)).copy()


def device_name() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def bake(
    surface: list[Plane],
    views: list[View],
    fallback: Callable[[np.ndarray, np.ndarray], np.ndarray],
    key: str | None = None,
    texels_per_m: float = TEXELS_PER_M,
    device: str | None = None,
) -> Baked:
    """Blend the views into a texture over the surface's UV rectangle. With the surface's key,
    a texel also needs all four pixels its colour is interpolated from to show that surface in
    the id pass: no colour bleeds in from a neighbouring surface at a seam."""
    import torch
    import torch.nn.functional as F

    dev = torch.device(device or device_name())
    u0 = min(p.rect[0] for p in surface)
    v0 = min(p.rect[1] for p in surface)
    u1 = max(p.rect[2] for p in surface)
    v1 = max(p.rect[3] for p in surface)
    tpm = min(texels_per_m, MAX_SIDE / max(u1 - u0, v1 - v0, 1e-6))
    cols, rows = max(1, math.ceil((u1 - u0) * tpm)), max(1, math.ceil((v1 - v0) * tpm))
    u1, v0 = u0 + cols / tpm, v1 - rows / tpm  # whole texels
    uu, vv = np.meshgrid(
        u0 + (np.arange(cols) + 0.5) / tpm, v1 - (np.arange(rows) + 0.5) / tpm
    )
    u_np, v_np = uu.ravel(), vv.ravel()
    which = np.full(len(u_np), -1)
    for i, p in enumerate(surface):
        inside = (
            (which < 0)
            & (u_np >= p.rect[0]) & (u_np <= p.rect[2])
            & (v_np >= p.rect[1]) & (v_np <= p.rect[3])
        )  # fmt: skip
        which[inside] = i

    def t(a: np.ndarray) -> "torch.Tensor":
        return torch.as_tensor(a, dtype=torch.float32, device=dev)

    n = len(u_np)
    uv1 = t(np.column_stack([u_np, v_np, np.ones(n)]))
    acc = torch.zeros((n, 3), device=dev)
    wsum = torch.zeros(n, device=dev)
    weights: list[float] = []
    for view in views:
        c = view.camera
        hom = torch.zeros((n, 3), device=dev)
        point = torch.zeros((n, 3), device=dev)
        normal = torch.zeros((n, 3), device=dev)
        for i, p in enumerate(surface):
            sel = torch.as_tensor(which == i, device=dev)
            hom[sel] = uv1[sel] @ t(homography(p, c)).T
            basis = t(np.column_stack([p.eu, p.ev, p.origin]))
            point[sel] = uv1[sel] @ basis.T
            normal[sel] = t(p.normal)
        z = hom[:, 2]
        px = hom[:, 0] / z.clamp_min(1e-6)
        py = hom[:, 1] / z.clamp_min(1e-6)
        to_eye = t(np.asarray(c.eye, dtype=float)) - point
        dist = to_eye.norm(dim=1).clamp_min(1e-6)
        cos = (to_eye * normal).sum(dim=1) / dist
        ok = (
            torch.as_tensor(which >= 0, device=dev)
            & (z > 1e-3)
            & (cos > MIN_COS)
            & (px >= 0.5)
            & (px <= c.width - 0.5)
            & (py >= 0.5)
            & (py <= c.height - 0.5)
        )  # fmt: skip: all four pixels a texel is interpolated from are in the image
        grid = torch.stack([px / c.width * 2 - 1, py / c.height * 2 - 1], dim=1)
        grid = grid.nan_to_num(0.0, 2.0, -2.0).clamp(-2, 2)[None, None]
        img = t(view.image).permute(2, 0, 1)[None]
        colour = F.grid_sample(img, grid, mode="bilinear", align_corners=False)[
            0, :, 0
        ].T
        if key is not None and view.ids is not None:
            sid = next((e.id for e in view.legend if e.key == key), None)
            ids = torch.as_tensor(view.ids, device=dev)
            x0 = torch.floor(px.nan_to_num(-1.0) - 0.5).clamp(-1, c.width).long()
            y0 = torch.floor(py.nan_to_num(-1.0) - 0.5).clamp(-1, c.height).long()
            for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
                xi, yi = (
                    (x0 + dx).clamp(0, c.width - 1),
                    (y0 + dy).clamp(0, c.height - 1),
                )
                ok &= ids[yi, xi] == (sid if sid is not None else -1)
        depth = t(view.depth)[None, None]
        seen = F.grid_sample(depth, grid, mode="bilinear", align_corners=False)[0, 0, 0]
        ok &= (
            seen - z
        ).abs() < DEPTH_TOL + DEPTH_REL * z  # bilinear: an occluding edge blends
        w = torch.where(ok, cos**2 / dist**2, torch.zeros_like(z))
        acc += w[:, None] * colour
        wsum += w
        weights.append(float(w.sum()))
    covered = wsum > 0
    fb = t(fallback(u_np, v_np))
    out = torch.where(covered[:, None], acc / wsum.clamp_min(1e-12)[:, None], fb)
    on = torch.as_tensor(which >= 0, device=dev)
    coverage = float(covered[on].float().mean()) if bool(on.any()) else 0.0
    total = sum(weights) or 1.0
    image = out.clamp(0, 1).reshape(rows, cols, 3)
    return Baked(
        image.cpu().numpy().astype(np.float64),
        (u0, v0, u1, v1),
        tpm,
        coverage,
        [w / total for w in weights],
    )


def approved_views(
    root: Path, variant_id: str, wanted: list[str] | None = None
) -> list[View]:
    """The variant's approved renders, or the ones named "<render_id>/<output_id>"."""
    views: list[View] = []
    for e in list_renders(root):
        if e.variant_id != variant_id:
            continue
        for o in e.outputs:
            if (f"{e.id}/{o.id}" in wanted) if wanted is not None else o.approved:
                views.append(load_view(root, e, o))
    if wanted is not None and len(views) != len(set(wanted)):
        found = {f"{v.source.render_id}/{v.source.output_id}" for v in views}
        raise ValueError(
            f"no render output {sorted(set(wanted) - found)} in this variant"
        )
    if not views:
        raise ValueError("no approved renders in this variant: approve one first")
    return views


def bake_variant(
    project_id: str,
    variant_id: str,
    outputs: list[str] | None = None,
    surfaces: list[str] | None = None,
    device: str | None = None,
) -> dict[str, object]:
    """Bake the variant's approved renders onto its planar surfaces (default: every wall face,
    floor and built-in front they see) and push one set_material op per baked surface."""
    root = project_dir(project_id)
    v = variant_store.get(project_id, variant_id)
    r = resolve(variant_store.load_base(project_id, v.base_version), v.ops)
    views = approved_views(root, variant_id, outputs)
    seen = {e.key for view in views for e in view.legend}
    keys = surfaces if surfaces is not None else sorted(k for k in seen if is_planar(k))
    bad = [k for k in keys if not is_planar(k) or k not in r.surfaces]
    if bad:
        raise ValueError(
            f"{bad} are not wall faces, floors or built-in fronts of this variant"
        )
    dev = device or device_name()
    ops: list[SetMaterial] = []
    skipped: dict[str, str] = {}
    for key in keys:
        surface = planes(r, key)
        if not surface:
            skipped[key] = "no geometry"
            continue
        current = r.surfaces[key].material_id
        prev = r.materials.get(current) if current else None
        if (
            prev is not None and prev.provenance is not None
        ):  # rebaking: start from what was
            current = prev.provenance.fallback_material_id
            prev = r.materials.get(current) if current else None
        colour = FALLBACK_COLOUR[key.split(":")[0]]
        result = bake(
            surface, views, lambda u, v, m=prev, c=colour: fallback_texels(m, c, u, v),
            key=key, device=dev,
        )  # fmt: skip
        if result.coverage < MIN_COVERAGE:
            skipped[key] = f"the renders see {result.coverage:.0%} of it"
            continue
        created = datetime.now(UTC).isoformat()
        mid = (
            "baked-"
            + hashlib.sha1(f"{variant_id}|{key}|{created}".encode()).hexdigest()[:12]
        )
        (root / "baked").mkdir(exist_ok=True)
        texels = (result.image * 255).round().astype(np.uint8)
        Image.fromarray(texels).save(root / "baked" / f"{mid}.png")
        sources = [
            view.source.model_copy(update={"share": round(share, 4)})
            for view, share in zip(views, result.shares, strict=True)
            if share > 0
        ]
        material = Material(
            id=mid,
            name=f"Baked {key}",
            kind="baked",
            base_color=rgb_to_hex(texels.reshape(-1, 3).mean(axis=0)),
            maps=MaterialMaps(base_color=f"projects/{project_id}/artifacts/baked/{mid}.png"),
            roughness=1.0,
            metalness=0.0,
            licence="own work: generated locally from approved renders",
            source="bake",
            uv_rect=result.rect,
            provenance=BakeProvenance(
                surface=key, fallback_material_id=current, sources=sources,
                coverage=round(result.coverage, 4), texels_per_m=result.texels_per_m,
                created=created,
            ),
        )  # fmt: skip
        ops.append(SetMaterial(surface=key, material_id=mid, material=material))
    if ops:
        variant_store.push(project_id, variant_id, ops)
    return {
        "baked": [op.surface for op in ops],
        "skipped": skipped,
        "renders": len(views),
        "device": dev,
    }
