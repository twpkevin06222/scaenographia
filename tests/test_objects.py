"""Reference objects: normalization, plan symbols, retrieval threshold, catalogue, and region
prompting with a reference object. No models run: meshes are synthetic, embeddings are fakes."""

import json
import math
from pathlib import Path

import numpy as np
import pytest
import trimesh

from scaenographia.design.variants import resolve
from scaenographia.objects import generate as gen
from scaenographia.objects import normalize as norm
from scaenographia.objects import retrieval, symbol
from scaenographia.objects.catalog import (
    CatalogItem,
    Provenance,
    find_category,
    load_catalog,
    register,
)
from scaenographia.prompting.region import Region
from scaenographia.prompting.resolvers import (
    ResolveError,
    place_object,
    reference_objects,
)
from scaenographia.prompting.tools import PlaceObjectInRegion
from scaenographia.scene.models import Room, Scene, Wall


def _box(extents, centre) -> trimesh.Trimesh:
    return trimesh.creation.box(
        extents, trimesh.transformations.translation_matrix(centre)
    )


def _sofa(back: str = "+x") -> list[trimesh.Trimesh]:
    """A seat (2 x 0.5 high x 0.9) with a tall thin back panel on the given side."""
    seat = _box((0.9, 0.45, 2.0), (0, 0.225, 0))  # long along z: the back runs along it
    if back == "+x":
        panel = _box((0.15, 0.9, 2.0), (0.375, 0.45, 0))
    else:
        panel = _box((0.15, 0.9, 2.0), (-0.375, 0.45, 0))
    return [seat, panel]


def _high_centre(meshes) -> np.ndarray:
    c = np.vstack([m.triangles_center for m in meshes])
    return c[c[:, 1] > 0.6].mean(axis=0)


@pytest.mark.parametrize("side", ["+x", "-x"])
def test_normalize_turns_the_back_to_minus_z(side):
    meshes = _sofa(side)
    scene, report = norm.normalize(meshes, dims=(2.0, 0.9, 0.85))
    assert report["back_detected"] == side.lstrip("+")
    out = [g for g in scene.dump() if isinstance(g, trimesh.Trimesh)]
    lo, hi = (
        np.min([m.bounds[0] for m in out], 0),
        np.max([m.bounds[1] for m in out], 0),
    )
    assert lo[1] == pytest.approx(0, abs=1e-9)  # on the ground
    assert (lo[0] + hi[0]) / 2 == pytest.approx(0, abs=1e-9)  # centred
    assert (hi - lo) == pytest.approx([2.0, 0.85, 0.9])  # w (x), h (y), d (z)
    assert report["size"] == [2.0, 0.9, 0.85]
    assert _high_centre(out)[2] < 0  # back at -z, so the front faces +z


def test_normalize_up_axis_flip_and_budget():
    m = trimesh.creation.icosphere(subdivisions=5)  # 20480 faces
    m.apply_transform(np.diag([0.5, 0.4, 1.0, 1.0]))  # tallest along z: a z-up model
    scene, report = norm.normalize([m], up="z", turn=1, budget=2000)
    assert report["turn"] == 1 and report["back_detected"] is None
    assert report["triangles_in"] == 20480 and report["triangles"] <= 2000
    lo, hi = scene.bounds
    assert hi[1] - lo[1] == pytest.approx(2.0, rel=0.02)  # z became y


def test_target_dims_precedence():
    typed, read, region = (1, 1, 1), (2, 2, 2), (3, 3, 3)
    assert norm.target_dims(typed, read, region, "sofa") == (typed, "typed")
    assert norm.target_dims(None, read, region, "sofa") == (read, "read")
    assert norm.target_dims(None, None, region, "sofa") == (region, "region")
    dims, why = norm.target_dims(None, None, None, "sofa")
    assert why == "prior" and dims is not None and dims[0] > 1.5
    assert norm.target_dims(None, None, None, "no-such-thing") == (None, "model")


def test_symbol_svg_has_shape_and_front_marker():
    svg = symbol.symbol_svg(_sofa())
    assert svg.startswith("<svg") and 'viewBox="0 0 100 100"' in svg
    assert "M44 92L50 99L56 92Z" in svg  # front marker at the bottom (+z)
    polys, (x0, z0, x1, z1) = symbol.silhouette(_sofa())
    assert sum(p.area for p in polys) == pytest.approx((x1 - x0) * (z1 - z0), rel=0.05)


def test_symbol_keeps_holes():
    # a ring (a round table with a hole) seen from above: the hole stays a hole
    ring = trimesh.creation.annulus(r_min=0.3, r_max=0.6, height=0.1)
    ring.apply_transform(
        trimesh.transformations.rotation_matrix(math.pi / 2, [1, 0, 0])
    )
    polys, _ = symbol.silhouette([ring])
    assert any(p.interiors for p in polys)
    img = symbol.thumbnail([ring], size=64)
    assert img.size == (64, 64)


def _unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def test_retrieval_threshold_and_category():
    catalog = {
        "sofa": CatalogItem(glb="a.glb", size=(2, 0.9, 0.8)),
        "sofa-b": CatalogItem(glb="b.glb", size=(2, 0.9, 0.8), category="sofa"),
        "lamp": CatalogItem(glb="c.glb", size=(0.4, 0.4, 1.6)),
    }
    vectors = {
        "sofa": _unit([1, 0.3, 0]),
        "sofa-b": _unit([1, 0.05, 0]),
        "lamp": _unit([1, 0, 0]),
    }
    q = _unit([1, 0, 0])
    ranked = retrieval.rank(q, vectors, catalog, "sofa")
    assert [i for i, _ in ranked] == [
        "sofa-b",
        "sofa",
    ]  # the lamp is the closest but off-category
    assert retrieval.best_match(ranked, 0.99) == ranked[0]
    assert (
        retrieval.best_match(ranked, 0.99, margin=0.1) is None
    )  # too close to the runner-up
    assert (
        retrieval.best_match(ranked, 0.9999) is None
    )  # below threshold: generate instead
    assert (
        retrieval.rank(q, vectors, catalog, "bed")[0][0] == "lamp"
    )  # no beds: all entries


def test_catalog_register_merge(tmp_path: Path):
    curated, local = tmp_path / "catalog.json", tmp_path / "catalog.local.json"
    curated.write_text(
        json.dumps({"_note": "x", "sofa": {"glb": "s.glb", "size": [2, 1, 1]}})
    )
    register("sofa", CatalogItem(glb="evil.glb", size=(1, 1, 1)), local)
    register(
        "ref-1",
        CatalogItem(glb="r.glb", size=(1, 1, 1), category="table", source="generated"),
        local,
    )
    cat = load_catalog(curated, local)
    assert cat["sofa"].glb == "s.glb"  # a local entry never replaces a curated id
    assert cat["ref-1"].source == "generated"
    assert find_category(cat, "table") == ("ref-1", cat["ref-1"])
    assert find_category(cat, "bed") is None


def test_region_prompt_places_a_reference_object():
    walls = [
        Wall(id="t", a=(0, 0), b=(6, 0), thickness=0.2, height=2.7, kind="exterior"),
        Wall(id="r", a=(6, 0), b=(6, 4), thickness=0.2, height=2.7, kind="exterior"),
        Wall(id="b", a=(6, 4), b=(0, 4), thickness=0.2, height=2.7, kind="exterior"),
        Wall(id="l", a=(0, 4), b=(0, 0), thickness=0.2, height=2.7, kind="exterior"),
    ]
    r = resolve(
        Scene(
            walls=walls,
            rooms=[Room(id="lr", label="Living", type="living", seed=(3, 2))],
        ),
        [],
    )
    ref = "a" * 32
    catalog = {
        "ref-abc": CatalogItem(glb="assets/local/ref-abc/model.glb", size=(1.4, 0.8, 0.75), category="dining_table",
                               source="generated", provenance=Provenance(reference_image=f"p/{ref}")),
    }  # fmt: skip
    assert list(reference_objects(catalog, [ref])) == ["ref-abc"]
    region = Region(kind="box", points=[(2, 1), (4, 3)])
    for rid in (ref, "ref-abc"):  # the LLM may name the image or the object
        [c] = place_object(
            PlaceObjectInRegion(reference_object_id=rid, fit="exact"),
            r,
            region,
            catalog,
        )
        obj = c.ops[0].object  # type: ignore[attr-defined]
        assert obj.asset_id == "ref-abc" and obj.category == "dining_table"
        assert (obj.dims.w, obj.dims.d) == (1.4, 0.8)
    with pytest.raises(ResolveError, match="reference viewer"):
        place_object(
            PlaceObjectInRegion(reference_object_id="b" * 32, fit="exact"),
            r,
            region,
            catalog,
        )


def test_reading_keeps_only_quoted_dimensions():
    from scaenographia.objects.reading import ReadDimensions, _quoted

    assert _quoted(
        ReadDimensions(
            width_cm=180,
            depth_cm=90,
            height_cm=85,
            source_text="W 180 x D 90 x H 85 cm",
        )
    )
    assert _quoted(
        ReadDimensions(
            width_cm=180, depth_cm=90, height_cm=85, source_text="1800 x 900 x 850 mm"
        )
    )
    assert _quoted(
        ReadDimensions(
            width_cm=180, depth_cm=90, height_cm=85, source_text="1.8 x 0.9 x 0.85 m"
        )
    )
    assert not _quoted(
        ReadDimensions(
            width_cm=180, depth_cm=90, height_cm=85, source_text="A black leather sofa."
        )
    )
    assert not _quoted(ReadDimensions(width_cm=180, source_text="140 x 78 cm"))


def test_trellis_refuses_to_run_without_its_weights(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    assert gen.missing_weights() == [(gen.MODEL, [])]

    def snap(repo: str) -> Path:
        d = tmp_path / f"hub/models--{repo.replace('/', '--')}/snapshots/abc"
        d.mkdir(parents=True, exist_ok=True)
        return d

    main = snap(gen.MODEL)
    (main / "pipeline.json").write_text(
        json.dumps(
            {
                "args": {
                    "models": {
                        "own": "ckpts/flow",
                        "borrowed": "org/large/ckpts/dec",
                    },
                    "image_cond_model": {"args": {"model_name": "org/encoder"}},
                }
            }
        )
    )
    (main / "ckpts").mkdir()
    for ext in (".json", ".safetensors"):
        (main / f"ckpts/flow{ext}").write_bytes(b"")
    assert gen.missing_weights() == [
        ("org/large", ["ckpts/dec.*"]),
        ("org/encoder", []),
    ]
    monkeypatch.setattr(gen, "python", lambda: Path(__file__))  # an env that "exists"
    with pytest.raises(gen.GenerateError, match="hf download org/encoder"):
        gen.generate(tmp_path / "cutout.png", tmp_path / "out.glb")

    (snap("org/large") / "ckpts").mkdir()
    for ext in (".json", ".safetensors"):
        (snap("org/large") / f"ckpts/dec{ext}").write_bytes(b"")
    enc = snap("org/encoder")
    (enc / "config.json").write_text("{}")
    (enc / "model.safetensors").write_bytes(b"")
    assert gen.missing_weights() == []
