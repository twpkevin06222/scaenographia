"""Wall meshes: the joined footprint extruded to the wall's height, openings cut with manifold3d.

Meshes are cached by their inputs (footprint, height, openings), so after an edit only the
walls whose inputs changed are rebuilt.
"""

import hashlib
import math
from collections import OrderedDict

import manifold3d
import numpy as np
from shapely import Polygon

from scaenographia.scene.models import Opening, Wall
from scaenographia.scene.resolved import WallMesh

CACHE_SIZE = 4096
_cache: OrderedDict[str, WallMesh] = OrderedDict()


GLB_FORMAT = (
    b"2"  # bump when to_glb's output changes: clients cache a key's GLB for good
)


def _key(wall: Wall, footprint: Polygon, openings: list[Opening]) -> str:
    h = hashlib.sha256(GLB_FORMAT + footprint.wkb)
    h.update(wall.model_dump_json(exclude={"id", "kind"}).encode())
    for o in openings:
        h.update(
            o.model_dump_json(exclude={"id", "wall_id", "hinge_side", "opens"}).encode()
        )
    return h.hexdigest()


def _build(
    wall: Wall, footprint: Polygon, openings: list[Opening]
) -> tuple[list[float], list[int]]:
    rings = [list(footprint.exterior.coords)[:-1]] + [
        list(r.coords)[:-1] for r in footprint.interiors
    ]
    solid = manifold3d.Manifold.extrude(
        manifold3d.CrossSection([[(x, y) for x, y, *_ in r] for r in rings]),
        wall.height,
    )
    (ax, ay), (bx, by) = wall.a, wall.b
    angle = math.degrees(math.atan2(by - ay, bx - ax))
    ux, uy = (bx - ax) / wall.length, (by - ay) / wall.length
    for o in openings:
        # Run past the floor or the top when the opening reaches them, so no skin is left.
        z0 = o.sill - 0.01 if o.sill <= 1e-6 else o.sill
        z1 = (
            o.sill + o.height + (0.01 if o.sill + o.height >= wall.height - 1e-6 else 0)
        )
        mid = o.offset + o.width / 2
        box = (
            manifold3d.Manifold.cube(
                (o.width, wall.thickness + 0.02, z1 - z0), center=True
            )
            .rotate((0, 0, angle))
            .translate((ax + ux * mid, ay + uy * mid, (z0 + z1) / 2))
        )
        solid = solid - box
    mesh = solid.to_mesh()
    verts = np.asarray(mesh.vert_properties, dtype=np.float64)[:, :3].round(6)
    return verts.ravel().tolist(), np.asarray(mesh.tri_verts).ravel().tolist()


def wall_mesh(wall: Wall, footprint: Polygon, openings: list[Opening]) -> WallMesh:
    key = _key(wall, footprint, openings)
    hit = _cache.get(key)
    if hit is None:
        vertices, faces = _build(wall, footprint, openings)
        hit = WallMesh(
            wall_id=wall.id, key=key, a=wall.a, b=wall.b, vertices=vertices, faces=faces
        )
        _cache[key] = hit
        if len(_cache) > CACHE_SIZE:
            _cache.popitem(last=False)
    else:
        _cache.move_to_end(key)
    return hit.model_copy(update={"wall_id": wall.id})


def cached(key: str) -> WallMesh | None:
    return _cache.get(key)


def wall_parts(mesh: WallMesh) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """The mesh split into "a" and "b", the wall's two faces (a: left of a->b), and "edge" (top,
    ends, reveals), each as unindexed triangles in glTF axes (y up) and their UVs in metres
    (along the wall, up). Plan (x, y, z up) -> glTF (x, z, y) mirrors, so winding is reversed."""
    v = np.asarray(mesh.vertices, dtype=np.float64).reshape(-1, 3)
    f = np.asarray(mesh.faces, dtype=np.int64).reshape(-1, 3)
    tri = v[f]  # (n, 3, 3), plan coordinates
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True) + 1e-12
    (ax, ay), (bx, by) = mesh.a, mesh.b
    u = np.array([bx - ax, by - ay, 0.0])
    u /= np.linalg.norm(u) or 1.0
    left = np.array([-u[1], u[0], 0.0])
    side = normal @ left
    rel = tri - np.array([ax, ay, 0.0])
    along, across, up = rel @ u, rel @ left, rel[..., 2]
    flat = np.abs(normal[:, 2]) > 0.5  # top or bottom
    keeps = {"a": side > 0.5, "b": side < -0.5}
    keeps["edge"] = ~(keeps["a"] | keeps["b"])
    parts: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, keep in keeps.items():
        if not keep.any():
            continue
        uv = np.stack([along, up], -1)  # faces: along the wall, up
        ends = keep & ~flat & (np.abs(normal @ u) > 0.5)
        uv[ends] = np.stack([across[ends], up[ends]], -1)
        uv[flat & keep] = np.stack([along[flat & keep], across[flat & keep]], -1)
        verts = tri[keep][:, ::-1].reshape(-1, 3)[
            :, [0, 2, 1]
        ]  # reversed winding, y up
        parts[name] = (verts, uv[keep][:, ::-1].reshape(-1, 2))
    return parts


def to_glb(mesh: WallMesh) -> bytes:
    """The mesh as binary glTF in wall_parts' three named parts, so each face can take its own
    material. UVs are metres, so a texture repeats every Material.uv_scale_m."""
    import trimesh
    from trimesh.visual import TextureVisuals

    scene = trimesh.Scene()
    for name, (verts, uv) in wall_parts(mesh).items():
        part = trimesh.Trimesh(
            verts, np.arange(len(verts)).reshape(-1, 3), process=False,
            visual=TextureVisuals(uv=uv),
        )  # fmt: skip
        scene.add_geometry(part, node_name=name, geom_name=name)
    return scene.export(
        file_type="glb", include_normals=True
    )  # faces are unshared: flat
