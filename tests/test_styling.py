"""Materials, the style hierarchy, the deterministic mapper and the styling prompt resolvers."""

import io
import json
from pathlib import Path

import numpy as np
import pytest
import trimesh

from scaenographia.design.variants import OP, replay
from scaenographia.design.variants import resolve as _resolve_ops
from scaenographia.geometry import meshes
from scaenographia.objects.catalog import CatalogItem, Provenance
from scaenographia.prompting.client import ToolCall
from scaenographia.prompting.region import Region
from scaenographia.prompting.resolvers import ResolveError, resolve_call
from scaenographia.prompting.tools import ApplyStyle, SetMaterial, SwapObjectDesign
from scaenographia.scene.models import Material, Scene, StyleSpec
from scaenographia.styling.colour import delta_e, delta_e_hex
from scaenographia.styling.library import MATERIALS
from scaenographia.styling.mapper import map_spec

FIXTURE = Path(__file__).parent / "fixtures" / "simple_apartment.json"
# The tracked library only: fetched PBR materials vary by machine.
CURATED = {k: Material.model_validate(v) for k, v in json.loads(MATERIALS.read_text()).items()
           if not k.startswith("_")}  # fmt: skip
POINT = Region(kind="point", points=[(0.0, 0.0)])


@pytest.fixture
def base() -> Scene:
    return Scene.model_validate_json(FIXTURE.read_text())


def resolve(base: Scene, ops: list):
    """Ops as dicts (parsed like the API does) or as Op objects."""
    return _resolve_ops(
        base, [OP.validate_python(o) if isinstance(o, dict) else o for o in ops]
    )


def test_ciede2000_matches_sharma_reference_pairs():
    # Sharma, Wu, Dalal (2005), table 1: pairs 1, 7 and 17.
    assert delta_e(
        np.array([50, 2.6772, -79.7751]), np.array([50, 0, -82.7485])
    ) == pytest.approx(2.0425, abs=1e-4)
    assert delta_e(np.array([50, 0, 0]), np.array([50, -1, 2])) == pytest.approx(
        2.3669, abs=1e-4
    )
    assert delta_e(np.array([50, 2.5, 0]), np.array([73, 25, -18])) == pytest.approx(
        27.1492, abs=1e-4
    )
    assert delta_e_hex("#808080", "#808080") == 0


GOLDEN = StyleSpec(
    name="Japandi", palette=["#efe9df", "#c8b89c"],
    roles=[
        {"role": "floor", "kind": "wood", "colour": "#c9a77c", "finish": "matte"},
        {"role": "walls", "kind": "paint", "colour": "#F1ECE3", "finish": "matte"},  # case-folded
        {"role": "textile", "kind": "fabric", "colour": "#d8cfc0", "finish": "textured"},
        {"role": "accent_wall", "kind": "paint", "colour": "#b0bca4", "finish": "matte"},
        {"role": "hardware", "kind": "metal", "colour": "#2a2a2a", "finish": "matte"},
        {"role": "builtin_front", "kind": "wood", "colour": "#ff00aa", "finish": "gloss"},
        {"role": "floor", "kind": "tile", "colour": "#ffffff", "finish": "gloss"},  # ignored
    ],
    furniture=["low oak"], mood=["calm"], lighting=["2700K"],
)  # fmt: skip


def test_mapper_golden_spec():
    m = map_spec(GOLDEN, CURATED)
    assert (
        m.style.roles
        == {
            "floor": "wood-light-oak",
            "walls": "paint-white",
            "textile": "fabric-oatmeal",
            "accent_wall": "paint-sage",
            "hardware": "steel-black",
            "builtin_front": "color-wood-ff00aa-gloss",  # nothing pink in the library: exact colour
        }
    )
    assert [x.id for x in m.new_materials] == ["color-wood-ff00aa-gloss"]
    assert m.new_materials[0].base_color == "#ff00aa"
    assert [c.exact for c in m.choices] == [False] * 5 + [True]
    assert all(c.delta_e < 4 for c in m.choices[:5])
    assert map_spec(GOLDEN, CURATED) == m  # deterministic, the id included


def test_mapper_never_crosses_kinds():
    spec = StyleSpec(name="x", palette=[], roles=[{"role": "floor", "kind": "glass", "colour": "#ffffff",
                                                   "finish": "gloss"}], furniture=[], mood=[], lighting=[])  # fmt: skip
    m = map_spec(spec, CURATED)
    assert m.style.roles["floor"] == "color-glass-ffffff-gloss"


def test_hierarchy_override_room_house_default(base):
    r = resolve(base, [])
    assert r.surfaces["wall:p3:b"].source == "default"
    assert r.surfaces["wall:p1:a"].role == "wet_wall"
    assert r.surfaces["object:table:body"].material_id is None  # no role: as modelled

    ops = [
        {"op": "apply_style", "style_id": "japandi", "scope": "house"},
        {
            "op": "apply_style",
            "style_id": "industrial",
            "scope": "room",
            "room_id": "living",
        },
        {"op": "set_material", "surface": "wall:p3:b", "material_id": "paint-sage"},
        {
            "op": "apply_style",
            "style_id": "industrial",
            "scope": "region",
            "surfaces": ["floor:bed1"],
        },
    ]
    r = resolve(base, ops)
    s = r.surfaces
    assert (
        s["wall:p3:b"].source == "override"
        and s["wall:p3:b"].material_id == "paint-sage"
    )
    assert s["wall:s1:a"].source == "room"  # living, industrial
    assert s["wall:p3:a"].source == "house"  # kitchen, japandi
    assert s["floor:bed1"].source == "surface_style"
    assert s["floor:bed2"].source == "house"
    assert "paint-sage" in r.materials and not r.warnings

    r = resolve(
        base,
        ops + [{"op": "set_material", "surface": "wall:p3:b", "material_id": None}],
    )
    assert r.surfaces["wall:p3:b"].source == "room"


def test_a_model_made_from_a_reference_keeps_its_look(base):
    cabinet = next(o for o in base.objects if o.id == "sofa")
    cabinet.category = "cabinet"  # builtin_front: the default style paints it white
    assert resolve(base, []).surfaces["object:sofa:body"].material_id is not None
    cabinet.source = "reference"
    s = resolve(base, []).surfaces["object:sofa:body"]
    assert s.material_id is None and s.source == "none"  # its texture is left alone
    paint = {
        "op": "set_material",
        "surface": "object:sofa:body",
        "material_id": "paint-sage",
    }
    assert (
        resolve(base, [paint]).surfaces["object:sofa:body"].material_id == "paint-sage"
    )


def test_accent_wall_falls_back_to_walls(base):
    walls_only = {
        "id": "plain",
        "name": "Plain",
        "roles": {"walls": "paint-sage"},
        "palette": [],
        "tags": [],
    }
    r = resolve(base, [
        {"op": "set_style", "style": walls_only},
        {"op": "apply_style", "style_id": "plain", "scope": "house"},
        {"op": "set_surface_role", "surface": "wall:s1:a", "role": "accent_wall"},
    ])  # fmt: skip
    assert r.surfaces["wall:s1:a"].role == "accent_wall"
    assert (
        r.surfaces["wall:s1:a"].material_id == "paint-sage"
    )  # the style has no accent_wall
    assert (
        r.surfaces["floor:living"].source == "default"
    )  # nor a floor: the default style's


def test_missing_material_is_flagged_not_dropped(base):
    r = resolve(
        base, [{"op": "set_material", "surface": "floor:living", "material_id": "nope"}]
    )
    assert r.scene.surface_materials["floor:living"] == "nope"  # kept, to fix
    assert r.surfaces["floor:living"].material_id is None  # drawn as modelled meanwhile
    assert any(w.code == "material_missing" and w.ids == ["living"] for w in r.warnings)


def test_bad_surface_key_is_refused(base):
    with pytest.raises(ValueError):
        replay(
            base,
            [
                OP.validate_python(
                    {"op": "set_material", "surface": "wall:nope:a", "material_id": "x"}
                )
            ],
        )


def _call(base: Scene, args, selected: list[str], catalog=None):
    name = {
        SetMaterial: "set_material",
        ApplyStyle: "apply_style",
        SwapObjectDesign: "swap_object_design",
    }
    return resolve_call(
        ToolCall(name[type(args)], args),
        resolve(base, []),
        POINT,
        catalog or {},
        selected,
    )


def test_set_material_offers_library_matches_then_the_exact_colour(base):
    args = SetMaterial(
        surfaces="selected", kind="paint", colour="#a9b49c", finish="matte"
    )
    cands = _call(base, args, ["wall:p3:b"])
    assert [o.op for o in cands[0].ops] == ["set_material"]
    assert cands[0].ops[0].surface == "wall:p3:b"
    exact = cands[-1].ops
    assert exact[0].op == "add_material" and exact[0].material.base_color == "#a9b49c"
    assert exact[1].material_id == exact[0].material.id
    resolve(base, exact)  # applies cleanly


def test_set_material_by_role_in_the_selected_room(base):
    args = SetMaterial(surfaces="walls", kind="paint", colour="#4a4a48", finish="matte")
    keys = {
        o.surface
        for o in _call(base, args, ["living"])[0].ops
        if o.op == "set_material"
    }
    r = resolve(base, [])
    assert keys and all(
        r.surfaces[k].room_id == "living" and r.surfaces[k].role == "walls"
        for k in keys
    )


def test_set_material_needs_a_selection(base):
    with pytest.raises(ResolveError):
        _call(
            base,
            SetMaterial(
                surfaces="selected", kind="paint", colour="#ffffff", finish="matte"
            ),
            [],
        )


def test_apply_style_to_a_room(base):
    (cand,) = _call(base, ApplyStyle(scope="room", style=GOLDEN), ["floor:bed1"])
    ops = [o.op for o in cand.ops]
    assert ops[-2:] == ["set_style", "apply_style"] and cand.ops[-1].room_id == "bed1"
    r = resolve(base, cand.ops)
    assert r.surfaces["floor:bed1"].source == "room"
    assert r.surfaces["floor:bed2"].source == "default"


def test_swap_keeps_the_anchor_and_footprint(base):
    catalog = {"ref-chair": CatalogItem(glb="assets/x.glb", size=(0.7, 0.8, 1.1), category="sofa",
                                        source="generated", provenance=Provenance(reference_image="p/abc"))}  # fmt: skip
    before = resolve(base, [])
    (cand,) = _call(
        base,
        SwapObjectDesign(reference_object_id="abc", which="selected"),
        ["object:sofa:body"],
        catalog,
    )
    after = resolve(base, cand.ops)
    old = next(o for o in before.scene.objects if o.id == "sofa")
    new = next(o for o in after.scene.objects if o.id == "sofa")
    assert new.asset_id == "ref-chair" and new.anchor == old.anchor
    assert (new.dims.w, new.dims.d, new.dims.h) == (old.dims.w, old.dims.d, 1.1)
    assert after.poses["sofa"] == before.poses["sofa"]


def test_swap_same_in_room_takes_every_one_of_the_category(base):
    catalog = {"ref-bed": CatalogItem(glb="assets/x.glb", size=(1.6, 2.0, 0.9), category="bed",
                                      provenance=Provenance(reference_image="p/abc"))}  # fmt: skip
    (cand,) = _call(
        base,
        SwapObjectDesign(reference_object_id="ref-bed", which="same_in_room"),
        ["bed_1"],
        catalog,
    )
    assert [o.object_id for o in cand.ops] == ["bed_1"]  # bed_2 is in another room


def test_wall_glb_has_a_b_and_edge_parts_with_metre_uvs(base):
    r = resolve(base, [])
    mesh = next(m for m in r.meshes if m.wall_id == "p3")
    scene = trimesh.load(io.BytesIO(meshes.to_glb(mesh)), file_type="glb")
    parts = scene.geometry
    assert {"a", "b", "edge"} <= set(parts)
    wall = next(w for w in base.walls if w.id == "p3")
    uv = parts["a"].visual.uv
    assert uv[:, 0].max() == pytest.approx(wall.length, abs=0.3) and uv[
        :, 1
    ].max() == pytest.approx(wall.height)


def test_wall_glb_parts_carry_normals(base):
    """Without normals three.js shades a normal-mapped material black."""
    import struct

    mesh = resolve(base, []).meshes[0]
    glb = meshes.to_glb(mesh)
    n = struct.unpack("<I", glb[12:16])[0]
    gltf = json.loads(glb[20 : 20 + n])
    assert all("NORMAL" in m["primitives"][0]["attributes"] for m in gltf["meshes"])
