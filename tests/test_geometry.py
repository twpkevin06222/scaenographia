import itertools

import numpy as np
import pytest
import shapely
import trimesh
from shapely.ops import unary_union

from scaenographia.geometry import meshes
from scaenographia.geometry.walls import footprints, from_shape, wall_geometry
from scaenographia.scene import Opening, Scene, Wall


def _scene(*segments, thickness=(0.2,), openings=()):
    t = itertools.cycle(thickness)
    walls = [
        Wall(id=f"w{i}", a=a, b=b, thickness=next(t), height=2.5)
        for i, (a, b) in enumerate(segments)
    ]
    return Scene(walls=walls, openings=list(openings))


def _corners(poly) -> int:
    return len(shapely.simplify(poly, 1e-9).exterior.coords) - 1


def _check_join(scene, area, corners):
    feet = footprints(scene)
    for p, q in itertools.combinations(feet.values(), 2):
        assert p.intersection(q).area < 1e-9  # pieces tile the join
    union = unary_union(list(feet.values()))
    assert union.geom_type == "Polygon" and not union.interiors
    assert union.area == pytest.approx(area)
    assert _corners(union) == corners
    _, outline = wall_geometry(scene, feet)
    assert len(outline) == 1 and _corners(from_shape(outline[0])) == corners


def test_l_join():
    _check_join(_scene(((0, 0), (4, 0)), ((0, 0), (0, 3))), 4.1 * 0.2 + 0.2 * 2.9, 6)


def test_l_join_unequal_thickness():
    scene = _scene(((0, 0), (4, 0)), ((0, 3), (0, 0)), thickness=(0.3, 0.1))
    _check_join(scene, 4.05 * 0.3 + 0.1 * 2.85, 6)


def test_t_join_on_wall_span():
    scene = _scene(((-2, 0), (2, 0)), ((0, 0), (0, 2)), thickness=(0.2, 0.1))
    _check_join(scene, 4 * 0.2 + 0.1 * 1.9, 8)


def test_t_join_at_shared_node():
    scene = _scene(((-2, 0), (0, 0)), ((0, 0), (2, 0)), ((0, 0), (0, 2)))
    _check_join(scene, 4 * 0.2 + 0.2 * 1.9, 8)


def test_x_join_at_node():
    arms = [((0, 0), p) for p in ((2, 0), (0, 2), (-2, 0), (0, -2))]
    _check_join(_scene(*arms), 2 * 4 * 0.2 - 0.04, 12)


def test_x_join_of_crossing_walls():
    scene = _scene(((-2, 0), (2, 0)), ((0, -2), (0, 2)))
    _, outline = wall_geometry(scene, footprints(scene))
    assert len(outline) == 1 and _corners(from_shape(outline[0])) == 12


def test_openings_cut_the_outline():
    door = Opening(id="d", wall_id="w0", type="door", offset=1, width=0.9, height=2.1)
    window = Opening(
        id="win", wall_id="w0", type="window", offset=2.5, width=1, height=1, sill=1
    )
    scene = _scene(((0, 0), (4, 0)), openings=[door, window])
    [geom], _ = wall_geometry(scene, footprints(scene))
    assert len(geom.outline) == 3
    assert sum(from_shape(s).area for s in geom.outline) == pytest.approx(
        (4 - 1.9) * 0.2
    )


def test_mesh_is_watertight_with_openings_cut():
    door = Opening(id="d", wall_id="w0", type="door", offset=1, width=0.9, height=2.1)
    window = Opening(
        id="win", wall_id="w0", type="window", offset=2.5, width=1, height=1, sill=1
    )
    scene = _scene(((0, 0), (4, 0)), openings=[door, window])
    wall = scene.walls[0]
    m = meshes.wall_mesh(wall, footprints(scene)["w0"], scene.openings)
    mesh = trimesh.Trimesh(
        np.reshape(m.vertices, (-1, 3)), np.reshape(m.faces, (-1, 3))
    )
    assert mesh.is_watertight
    expected = 4 * 0.2 * 2.5 - 0.9 * 0.2 * 2.1 - 1 * 0.2 * 1
    assert mesh.volume == pytest.approx(expected)
