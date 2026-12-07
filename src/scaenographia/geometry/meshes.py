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


def _key(wall: Wall, footprint: Polygon, openings: list[Opening]) -> str:
    h = hashlib.sha256(footprint.wkb)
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
        hit = WallMesh(wall_id=wall.id, key=key, vertices=vertices, faces=faces)
        _cache[key] = hit
        if len(_cache) > CACHE_SIZE:
            _cache.popitem(last=False)
    else:
        _cache.move_to_end(key)
    return hit.model_copy(update={"wall_id": wall.id})


def cached(key: str) -> WallMesh | None:
    return _cache.get(key)


def to_glb(mesh: WallMesh) -> bytes:
    """The mesh as binary glTF, y up: plan (x, y, z up) -> glTF (x, z, y). That swap mirrors,
    so each triangle's winding is reversed to keep it facing out."""
    import trimesh

    v = np.asarray(mesh.vertices, dtype=np.float64).reshape(-1, 3)[:, [0, 2, 1]]
    f = np.asarray(mesh.faces, dtype=np.int64).reshape(-1, 3)[:, ::-1]
    mesh3 = trimesh.Trimesh(v, f, process=False)
    mesh3.unmerge_vertices()  # flat shading: a corner shared by two faces gets two normals
    return mesh3.export(file_type="glb")
