"""Put any furniture model into the catalogue's convention: y up, front facing +z, standing on
y = 0, centred on x and z, scaled to its target size in metres, under a triangle budget, with
its PBR materials kept.

Up axis: glTF and OBJ are y-up by convention, and so is what TRELLIS.2 writes; anything else
says so (`up`). Front: the side with the largest flat vertical face near its edge, in the model's upper half,
is the back (a sofa's back, a bed's headboard, a chair's back, a cabinet's back panel); when no side clearly wins, the
convention (+z) stands. `turn` overrides it in quarter turns, which is the editor's flip control.
"""

import math
import subprocess
from pathlib import Path
from typing import Literal

import numpy as np
import trimesh
import yaml

from scaenographia.objects.catalog import ASSETS

Up = Literal["y", "-y", "z", "-z", "x", "-x"]
Dims = tuple[float, float, float]  # width (x), depth (z), height (y), metres

TRIANGLE_BUDGET = 60_000
BACK_RATIO = 1.5  # the back's flat area must beat the next side's by this much
SIZE_PRIORS = ASSETS / "size_priors.yaml"

_AXES = {
    "x": (1, 0, 0), "-x": (-1, 0, 0), "y": (0, 1, 0), "-y": (0, -1, 0), "z": (0, 0, 1),
    "-z": (0, 0, -1),
}  # fmt: skip
MODEL_EXTS = {".glb", ".gltf", ".obj", ".fbx"}


class NormalizeError(ValueError):
    pass


def load(path: Path) -> list[trimesh.Trimesh]:
    """The model's meshes with their scene transforms applied. FBX goes through FBX2glTF
    (`FBX2glTF` on PATH): trimesh cannot read it."""
    ext = path.suffix.lower()
    if ext not in MODEL_EXTS:
        raise NormalizeError(
            f"unsupported model type {ext}; use one of {sorted(MODEL_EXTS)}"
        )
    if ext == ".fbx":
        out = path.with_suffix(".converted.glb")
        try:
            subprocess.run(
                ["FBX2glTF", "--binary", "--input", str(path), "--output", str(out.with_suffix(""))],
                check=True, capture_output=True, timeout=300,
            )  # fmt: skip
        except (OSError, subprocess.CalledProcessError) as e:
            raise NormalizeError(
                f"FBX needs FBX2glTF on PATH ({e}); or export the model as GLB/OBJ"
            ) from e
        path = out
    scene = trimesh.load(path, force="scene")
    meshes = [
        g for g in scene.dump() if isinstance(g, trimesh.Trimesh) and len(g.faces)
    ]
    if not meshes:
        raise NormalizeError(f"{path.name} has no triangles")
    return meshes


def _apply(meshes: list[trimesh.Trimesh], m: np.ndarray) -> None:
    for mesh in meshes:
        mesh.apply_transform(m)


def _bounds(meshes: list[trimesh.Trimesh]) -> np.ndarray:
    return np.array(
        [
            np.min([m.bounds[0] for m in meshes], 0),
            np.max([m.bounds[1] for m in meshes], 0),
        ]
    )


def up_rotation(up: Up) -> np.ndarray:
    """Rotation taking the model's up axis to +y."""
    a = np.array(_AXES[up], float)
    y = np.array([0.0, 1.0, 0.0])
    if np.allclose(a, y):
        return np.eye(4)
    if np.allclose(a, -y):
        return trimesh.transformations.rotation_matrix(math.pi, [1, 0, 0])
    return trimesh.transformations.rotation_matrix(
        math.acos(float(a @ y)), np.cross(a, y)
    )


def back_side(meshes: list[trimesh.Trimesh]) -> str | None:
    """Which horizontal side (+x, -x, +z, -z) is the back, or None when no side clearly is."""
    lo, hi = _bounds(meshes)
    size = hi - lo
    area = dict.fromkeys(("x", "-x", "z", "-z"), 0.0)
    for m in meshes:
        n, c, a = m.face_normals, m.triangles_center, m.area_faces
        for side in area:
            k = 0 if "x" in side else 2
            s = -1.0 if side.startswith("-") else 1.0
            edge = hi[k] if s > 0 else lo[k]
            near = np.abs(c[:, k] - edge) <= 0.1 * size[k]
            facing = n[:, k] * s > 0.9
            high = (
                c[:, 1] >= lo[1] + 0.5 * size[1]
            )  # a back stands above the seat or mattress
            area[side] += float(a[near & facing & high].sum())
    ranked = sorted(area.items(), key=lambda kv: -kv[1])
    (best, a1), (_, a2) = ranked[0], ranked[1]
    total = sum(float(m.area) for m in meshes)
    if a1 < 0.01 * total or a1 < BACK_RATIO * a2:
        return None
    return best


_TURN_FROM_BACK = {
    "-z": 0,
    "z": 180,
    "x": 90,
    "-x": 270,
}  # quarter turns putting the back at -z


def decimate(mesh: trimesh.Trimesh, target_faces: int) -> trimesh.Trimesh:
    """Quadric decimation that carries UVs along: each kept vertex keeps one of the UVs it was
    merged from, so textures stay mapped (seams may soften)."""
    import fast_simplification

    if len(mesh.faces) <= target_faces:
        return mesh
    reduction = 1 - target_faces / len(mesh.faces)
    pts, faces, collapses = fast_simplification.simplify(
        mesh.vertices, mesh.faces, target_reduction=reduction, return_collapses=True
    )
    _, _, mapping = fast_simplification.replay_simplification(
        mesh.vertices, mesh.faces, collapses
    )
    visual = mesh.visual
    uv = getattr(visual, "uv", None)
    if isinstance(visual, trimesh.visual.TextureVisuals) and uv is not None:
        new_uv = np.zeros((len(pts), 2))
        new_uv[mapping] = uv  # the last old vertex merged into a new one wins
        visual = trimesh.visual.TextureVisuals(uv=new_uv, material=visual.material)
    elif isinstance(visual, trimesh.visual.ColorVisuals):
        visual = trimesh.visual.ColorVisuals(face_colors=None)
    return trimesh.Trimesh(pts, faces, visual=visual, process=False)


def size_prior(category: str) -> Dims | None:
    priors = yaml.safe_load(SIZE_PRIORS.read_text()) or {}
    p = priors.get(category)
    return (float(p["w"]), float(p["d"]), float(p["h"])) if p else None


def target_dims(
    typed: Dims | None, read: Dims | None, region: Dims | None, category: str
) -> tuple[Dims | None, str]:
    """Typed dims > dims read off the reference (a product page's "140x78 cm") > the region's
    box > the category's size prior. Returns the dims and which one won."""
    for dims, why in ((typed, "typed"), (read, "read"), (region, "region")):
        if dims is not None:
            return dims, why
    prior = size_prior(category)
    return prior, ("prior" if prior else "model")


def normalize(
    meshes: list[trimesh.Trimesh], dims: Dims | None = None, up: Up = "y", turn: int | None = None,
    budget: int = TRIANGLE_BUDGET,
) -> tuple[trimesh.Scene, dict[str, object]]:  # fmt: skip
    """Normalize in place and return the scene to export plus what was decided. `turn`: quarter
    turns about y (None: from the back-side heuristic). `dims`: None keeps the model's size."""
    _apply(meshes, up_rotation(up))
    back = back_side(meshes)
    quarter = turn if turn is not None else _TURN_FROM_BACK.get(back or "-z", 0) // 90
    _apply(
        meshes,
        trimesh.transformations.rotation_matrix(quarter * math.pi / 2, [0, 1, 0]),
    )
    lo, hi = _bounds(meshes)
    _apply(
        meshes,
        trimesh.transformations.translation_matrix(
            [-(lo[0] + hi[0]) / 2, -lo[1], -(lo[2] + hi[2]) / 2]
        ),
    )
    size = hi - lo
    if np.any(size <= 0):
        raise NormalizeError("the model is flat along an axis")
    if dims is not None:
        w, d, h = dims
        _apply(meshes, np.diag([w / size[0], h / size[1], d / size[2], 1.0]))
    total = sum(len(m.faces) for m in meshes)
    if total > budget:
        meshes = [
            decimate(m, max(4, round(len(m.faces) * budget / total))) for m in meshes
        ]
    scene = trimesh.Scene()
    for i, m in enumerate(meshes):
        scene.add_geometry(m, geom_name=f"part{i}")
    lo, hi = _bounds(meshes)
    final = hi - lo
    report: dict[str, object] = {
        "back_detected": back,
        "turn": quarter % 4,
        "triangles_in": total,
        "triangles": sum(len(m.faces) for m in meshes),
        "size": [
            round(float(final[0]), 3),
            round(float(final[2]), 3),
            round(float(final[1]), 3),
        ],
    }
    return scene, report
