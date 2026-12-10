"""Control passes from the 3D view -> data/<id>/renders/<render_id>/, and masks over them.

The browser sends the beauty, normals and object-ID passes as 8-bit PNGs, linear view depth as
raw float32 (browsers can't write 16-bit PNGs), and a legend of object-ID -> surface key. Here
depth becomes a 16-bit PNG with its near/far, edges are derived from the ID, normal and depth
passes, and each legend entry gets its room, role, object and category from the resolved scene,
so the client holds none of that logic.

    beauty.png  normals.png  ids.png (id = R + 256 G, 0 = nothing)  depth.png (uint16, linear:
    0 = near, 65535 = far or background)  depth_control.png (8-bit, near white)  edges.png
    passes.json (RenderPasses)  outputs/<n>.png + <n>.json (RenderOutput)
"""

import io
import re
import shutil
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from PIL import Image
from pydantic import Field

from scaenographia.design.variants import Point3
from scaenographia.scene.models import Model, Role
from scaenographia.scene.resolved import ResolvedScene

LONG_SIDES = (1024, 1328)
RENDER_ID = re.compile(r"^[0-9a-f]{32}$")
NORMAL_EDGE_COS = np.cos(np.radians(30))  # normals turning more than this make an edge
DEPTH_EDGE = 0.05  # a relative depth jump this big makes an edge


class RenderCamera(Model):
    """The 3D view's camera in plan metres, z up (as SavedView), and the passes' size."""

    eye: Point3
    target: Point3
    fov_deg: float = Field(gt=1, lt=170, description="Vertical field of view.")
    width: int
    height: int
    near: float = Field(0.0, description="Depth of 0 in depth.png, metres (set here).")
    far: float = Field(
        0.0, description="Depth of 65535 in depth.png, metres (set here)."
    )


class LegendEntry(Model):
    id: int = Field(ge=1, le=65535)
    key: str = Field(description="Surface key, e.g. floor:living, object:sofa:body.")
    room_id: str | None
    role: Role | None
    object_id: str | None
    category: str | None


class RenderPasses(Model):
    id: str
    variant_id: str
    room_id: str | None = Field(description="The room with the most pixels in view.")
    view: str | None = Field(description="The saved view it was taken from, if any.")
    camera: RenderCamera
    legend: list[LegendEntry]
    created: datetime


class RenderOutput(Model):
    """One generated image and everything needed to make it again."""

    id: str
    render_id: str
    variant_id: str
    room_id: str | None
    image: str = Field(
        description="Path in the project, e.g. renders/<id>/outputs/1.png."
    )
    backend: str
    model: str
    seed: int
    prompt: str
    negative_prompt: str
    strengths: dict[str, float | str]
    lighting: str | None
    extra_text: str
    reference: str | None = Field(description="Reference image used, project path.")
    style_lock: str | None = Field(description="The approved render reused, if locked.")
    approved: bool = False
    created: datetime
    report: dict[str, float | int | str] = Field(default_factory=dict)


class RenderEntry(RenderPasses):
    outputs: list[RenderOutput]


class PassError(ValueError):
    pass


def check_size(w: int, h: int) -> None:
    if max(w, h) not in LONG_SIDES or w % 16 or h % 16:
        raise PassError(
            f"passes are {w}x{h}: the long side must be one of {LONG_SIDES} and both sides "
            "multiples of 16"
        )


def describe(r: ResolvedScene, key: str, id_: int) -> LegendEntry:
    """A legend entry for a surface key, from the resolved scene."""
    s = r.surfaces.get(key)
    room, role = (s.room_id, s.role) if s else (None, None)
    object_id = category = None
    kind, _, rest = key.partition(":")
    ref = rest.split(":")[0]
    if kind == "object":
        obj = next((o for o in r.scene.objects if o.id == ref), None)
        if obj:
            object_id, category = obj.id, obj.category
            room = room or obj.anchor.room_id
    elif kind == "builtin" and ref in r.builtins:
        b = r.builtins[ref]
        object_id = ref
        category = next(x.family for x in r.scene.builtins if x.id == ref)
        room = room or b.room_id
    elif kind in ("floor", "ceiling", "skirting"):
        room = room or ref
    return LegendEntry(
        id=id_, key=key, room_id=room, role=role, object_id=object_id, category=category
    )


def _png(img: Image.Image, path: Path) -> None:
    img.save(path, optimize=False)


def _rgb(data: bytes, w: int, h: int, name: str) -> np.ndarray:
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except OSError as e:
        raise PassError(f"{name} is not a readable image: {e}") from None
    if img.size != (w, h):
        raise PassError(f"{name} is {img.size[0]}x{img.size[1]}, expected {w}x{h}")
    return np.asarray(img.convert("RGB"))


def edges(ids: np.ndarray, normals: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """Bool edge map: object-ID boundaries, creases (normals turning) and depth jumps."""
    n = normals.astype(np.float32) / 127.5 - 1
    n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-6)
    out = np.zeros(ids.shape, bool)
    for axis in (0, 1):
        a = [slice(None)] * 2
        b = [slice(None)] * 2
        a[axis], b[axis] = slice(1, None), slice(None, -1)
        ta, tb = tuple(a), tuple(b)
        cut = ids[ta] != ids[tb]
        cut |= (n[ta] * n[tb]).sum(axis=2) < NORMAL_EDGE_COS
        da, db = depth[ta], depth[tb]
        cut |= np.abs(da - db) > DEPTH_EDGE * np.maximum(np.minimum(da, db), 1e-3)
        out[ta] |= cut
    return out


def save_passes(
    root: Path,
    render_id: str,
    variant_id: str,
    r: ResolvedScene,
    camera: RenderCamera,
    legend: dict[int, str],
    view: str | None,
    beauty: bytes,
    normals: bytes,
    ids: bytes,
    depth: bytes,
) -> RenderPasses:
    """Check and store the passes from the browser (all top row first)."""
    w, h = camera.width, camera.height
    check_size(w, h)
    beauty_rgb = _rgb(beauty, w, h, "beauty")
    normals_rgb = _rgb(normals, w, h, "normals")
    # Raw uint16 ids, not a PNG: a browser's canvas may colour-manage a PNG and shift the codes.
    if len(ids) != w * h * 2:
        raise PassError(f"ids has {len(ids)} bytes, expected {w * h * 2} (uint16)")
    id_map = np.frombuffer(ids, "<u2").reshape(h, w).astype(np.int32)
    id_rgb = np.stack([id_map % 256, id_map // 256, np.zeros_like(id_map)], axis=-1)
    if len(depth) != w * h * 4:
        raise PassError(f"depth has {len(depth)} bytes, expected {w * h * 4} (float32)")
    d = np.frombuffer(depth, "<f4").reshape(h, w).astype(np.float64)
    unknown = set(np.unique(id_map).tolist()) - set(legend) - {0}
    if unknown:
        raise PassError(f"ids {sorted(unknown)[:5]} are not in the legend")

    valid = np.isfinite(d) & (d > 0)
    near = float(d[valid].min()) if valid.any() else 0.0
    far = float(d[valid].max()) if valid.any() else 0.0
    span = far - near if far > near else 1.0
    d16 = np.where(valid, np.round((d - near) / span * 65535), 65535).astype(np.uint16)
    linear = np.where(
        valid, d, far * 2 if far else 1.0
    )  # background: beyond everything

    out = root / "renders" / render_id
    (out / "outputs").mkdir(parents=True, exist_ok=False)
    _png(Image.fromarray(beauty_rgb), out / "beauty.png")
    _png(Image.fromarray(normals_rgb), out / "normals.png")
    _png(Image.fromarray(id_rgb.astype(np.uint8)), out / "ids.png")
    _png(Image.fromarray(d16), out / "depth.png")  # mode I;16
    control = np.where(valid, 255 - (d16 >> 8), 0).astype(np.uint8)  # near white
    _png(Image.fromarray(control), out / "depth_control.png")
    e = edges(id_map, normals_rgb, linear)
    _png(Image.fromarray((e * 255).astype(np.uint8)), out / "edges.png")

    entries = [describe(r, key, i) for i, key in sorted(legend.items())]
    rooms = {x.id: x.room_id for x in entries}
    counts: dict[str, int] = {}
    for i, c in zip(*np.unique(id_map, return_counts=True), strict=True):
        room = rooms.get(int(i))
        if room:
            counts[room] = counts.get(room, 0) + int(c)
    passes = RenderPasses(
        id=render_id,
        variant_id=variant_id,
        room_id=max(sorted(counts), key=lambda k: counts[k]) if counts else None,
        view=view,
        camera=camera.model_copy(update={"near": near, "far": far}),
        legend=entries,
        created=datetime.now(UTC),
    )
    (out / "passes.json").write_text(passes.model_dump_json(indent=1))
    return passes


def load_passes(root: Path, render_id: str) -> RenderPasses:
    path = root / "renders" / render_id / "passes.json"
    if not RENDER_ID.fullmatch(render_id) or not path.is_file():
        raise KeyError(f"no render {render_id}")
    return RenderPasses.model_validate_json(path.read_text())


def load_outputs(root: Path, render_id: str) -> list[RenderOutput]:
    load_passes(root, render_id)  # KeyError for an unknown or malformed id
    # <n>.json only: <n>.job.json beside it is the backend's job, not an output.
    folder = root / "renders" / render_id / "outputs"
    paths = [p for p in folder.glob("*.json") if p.stem.isdigit()]
    outs = [RenderOutput.model_validate_json(p.read_text()) for p in paths]
    return sorted(outs, key=lambda o: o.created)


def delete_output(root: Path, render_id: str, output_id: str) -> None:
    """Delete one generated image and its records; the view goes too once it has no image left."""
    if not any(o.id == output_id for o in load_outputs(root, render_id)):
        raise KeyError(f"no image {output_id} in render {render_id}")
    folder = root / "renders" / render_id
    for name in (f"{output_id}.png", f"{output_id}.json", f"{output_id}.job.json"):
        (folder / "outputs" / name).unlink(missing_ok=True)
    if not load_outputs(root, render_id):
        delete_render(root, render_id)


def delete_render(root: Path, render_id: str) -> None:
    """Delete a view's passes and every image made from it."""
    load_passes(root, render_id)  # KeyError for an unknown or malformed id
    shutil.rmtree(root / "renders" / render_id)


def list_renders(root: Path) -> list[RenderEntry]:
    entries = [
        RenderEntry(
            **load_passes(root, p.parent.name).model_dump(),
            outputs=load_outputs(root, p.parent.name),
        )
        for p in (root / "renders").glob("*/passes.json")
    ]
    return sorted(entries, key=lambda e: e.created)


def mask(
    root: Path,
    render_id: str,
    *,
    room: str | None = None,
    role: Role | None = None,
    category: str | None = None,
    object_id: str | None = None,
) -> np.ndarray:
    """Bool mask (height x width) of the pixels whose surface matches every filter given."""
    passes = load_passes(root, render_id)
    wanted = [
        e.id
        for e in passes.legend
        if (room is None or e.room_id == room)
        and (role is None or e.role == role)
        and (category is None or e.category == category)
        and (object_id is None or e.object_id == object_id)
    ]
    rgb = np.asarray(
        Image.open(root / "renders" / render_id / "ids.png").convert("RGB")
    )
    id_map = rgb[..., 0].astype(np.int32) + 256 * rgb[..., 1]
    return np.isin(id_map, wanted)
