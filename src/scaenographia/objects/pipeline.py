"""Reference image -> catalogue object, in steps the editor can stop between:

1. cut_out: a click or box on the reference image -> SAM 2.1 mask -> RGBA cutout (a draft)
2. read: the local VLM reads the cutout + full image -> category, style, materials, dims
3. make: catalogue retrieval (SigLIP 2) above a threshold, else generation (TRELLIS.2) ->
   normalize -> plan symbol + thumbnail -> registered in the local catalogue
Bought models skip 1-3 through import_model. Drafts live in data/<project>/objects/<draft>/;
finished assets in assets/local/<asset id>/.
"""

import json
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from PIL import Image

from scaenographia.objects import normalize as norm
from scaenographia.objects import retrieval, segment, symbol
from scaenographia.objects.catalog import (
    ASSETS,
    LOCAL,
    CatalogItem,
    Provenance,
    categories,
    load_catalog,
    register,
)
from scaenographia.objects.generate import generate
from scaenographia.objects.reading import ObjectReading, read_object
from scaenographia.storage import project_dir

Loader = Callable[[], Any]
REF_ID_LEN = 32


class ObjectError(ValueError):
    pass


def _draft_dir(project_id: str, draft_id: str) -> Path:
    if not draft_id.isalnum():
        raise ObjectError(f"bad draft id {draft_id!r}")
    d = project_dir(project_id) / "objects" / draft_id
    if not d.is_dir():
        raise ObjectError(f"no object draft {draft_id}")
    return d


def reference_path(project_id: str, reference_id: str) -> Path:
    if len(reference_id) != REF_ID_LEN or not reference_id.isalnum():
        raise ObjectError(f"bad reference id {reference_id!r}")
    found = sorted(
        (project_dir(project_id) / "inputs" / "references").glob(f"{reference_id}.*")
    )
    if not found:
        raise ObjectError(f"no reference image {reference_id}")
    return found[0]


def _rgb(path: Path) -> np.ndarray:
    img = Image.open(path).convert("RGBA")
    white = Image.new("RGBA", img.size, "white")
    return np.asarray(Image.alpha_composite(white, img).convert("RGB"))


def cut_out(
    project_id: str, reference_id: str, sam: Loader, point: list[float] | None = None,
    box: list[float] | None = None,
) -> dict[str, Any]:  # fmt: skip
    rgb = _rgb(reference_path(project_id, reference_id))
    mask, score = segment.segment(
        sam(),
        rgb,
        None if point is None else (point[0], point[1]),
        None if box is None else (box[0], box[1], box[2], box[3]),
    )
    draft_id = uuid.uuid4().hex[:12]
    d = project_dir(project_id) / "objects" / draft_id
    d.mkdir(parents=True)
    segment.cutout(rgb, mask).save(d / "cutout.png")
    Image.fromarray(mask.astype(np.uint8) * 255).save(d / "mask.png")
    meta = {
        "reference_id": reference_id,
        "point": point,
        "box": box,
        "score": round(score, 4),
    }
    (d / "draft.json").write_text(json.dumps(meta))
    return {
        "draft_id": draft_id,
        "cutout": f"objects/{draft_id}/cutout.png",
        "score": meta["score"],
    }


def read(project_id: str, draft_id: str, client: Any = None) -> ObjectReading:
    d = _draft_dir(project_id, draft_id)
    meta = json.loads((d / "draft.json").read_text())
    reading = read_object(
        d / "cutout.png", reference_path(project_id, meta["reference_id"]),
        categories(load_catalog()), client,
    )  # fmt: skip
    (d / "reading.json").write_text(reading.model_dump_json(indent=1))
    return reading


def _save_asset(asset_id: str, scene: trimesh.Scene) -> dict[str, str]:
    """Write the normalized model, its plan symbol and thumbnail; paths relative to the repo."""
    out = LOCAL / asset_id
    out.mkdir(parents=True, exist_ok=True)
    scene.export(out / "model.glb")
    meshes = [g for g in scene.dump() if isinstance(g, trimesh.Trimesh)]
    (out / "symbol.svg").write_text(symbol.symbol_svg(meshes))
    symbol.thumbnail(meshes).save(out / "thumb.png")
    rel = out.relative_to(ASSETS.parent)
    return {
        "glb": f"{rel}/model.glb",
        "symbol": f"{rel}/symbol.svg",
        "thumbnail": f"{rel}/thumb.png",
    }


def _dims_from(
    params: dict[str, Any], reading: ObjectReading | None, category: str
) -> tuple[norm.Dims | None, str]:
    typed = params.get("dims_cm")
    typed_m = (typed["w"] / 100, typed["d"] / 100, typed["h"] / 100) if typed else None
    region = params.get(
        "region_m"
    )  # [w, d] of the box it will go in; height from the prior
    region_m = None
    if region:
        prior = norm.size_prior(category)
        region_m = (float(region[0]), float(region[1]), prior[2] if prior else 0.75)
    return norm.target_dims(
        typed_m, reading.dims_m() if reading else None, region_m, category
    )


def make(
    project_id: str, draft_id: str, params: dict[str, Any], siglip: Loader, unload: Callable[[], None],
) -> dict[str, Any]:  # fmt: skip
    """Retrieve or generate the draft's object and register it. params: mode (auto | retrieve |
    generate), dims_cm {w, d, h}, region_m [w, d], category, turn, seed, threshold."""
    d = _draft_dir(project_id, draft_id)
    meta = json.loads((d / "draft.json").read_text())
    reading = (
        ObjectReading.model_validate_json((d / "reading.json").read_text())
        if (d / "reading.json").exists()
        else None
    )
    category = params.get("category") or (reading.category if reading else None)
    if not category:
        raise ObjectError("no category: read the object first or give one")
    dims, dims_source = _dims_from(params, reading, category)
    mode = params.get("mode", "auto")
    asset_id = f"ref-{draft_id}"
    provenance = Provenance(reference_image=f"{project_id}/{meta['reference_id']}")
    style = reading.style_tags if reading else []
    catalog = load_catalog()
    ranked: list[tuple[str, float]] = []

    if mode != "generate":
        pack = siglip()
        query = retrieval.embed(pack, [Image.open(d / "cutout.png")])[0]
        ranked = retrieval.rank(
            query, retrieval.index(pack, catalog), catalog, category
        )
        match = retrieval.best_match(
            ranked, float(params.get("threshold", retrieval.THRESHOLD))
        )
        if match is not None:
            mid, score = match
            m = catalog[mid]
            item = CatalogItem(
                glb=m.glb, size=dims or m.size, category=category, symbol=m.symbol, thumbnail=m.thumbnail,
                style_tags=style, source="retrieved", licence=m.licence,
                provenance=provenance.model_copy(update={"model": "SigLIP 2 (timm/ViT-B-16-SigLIP2-256)",
                                                         "retrieved_from": mid, "score": round(score, 4)}),
            )  # fmt: skip
            register(asset_id, item)
            return {"asset_id": asset_id, "source": "retrieved", "match": mid, "score": round(score, 4),
                    "dims_from": dims_source, "top": ranked[:5]}  # fmt: skip
        if mode == "retrieve":
            best = f"{ranked[0][0]} at {ranked[0][1]:.2f}" if ranked else "nothing"
            raise ObjectError(f"no catalogue match above the threshold (best: {best})")

    unload()  # TRELLIS.2 runs in its own process and needs the VRAM
    seed = int(params.get("seed", 0))
    report = generate(d / "cutout.png", d / "generated.glb", seed=seed)
    scene, decided = norm.normalize(
        norm.load(d / "generated.glb"), dims, turn=params.get("turn")
    )
    paths = _save_asset(asset_id, scene)
    size = tuple(decided["size"])  # type: ignore[arg-type]
    item = CatalogItem(
        **paths, size=size, category=category, style_tags=style, source="generated",  # type: ignore[arg-type]
        licence="generated with TRELLIS.2 (MIT) from your reference image",
        provenance=provenance.model_copy(update={"model": str(report["model"]), "seed": seed}),
    )  # fmt: skip
    register(asset_id, item)
    return {"asset_id": asset_id, "source": "generated", "dims_from": dims_source, "normalize": decided,
            "trellis": report, "top": ranked[:5]}  # fmt: skip


def import_model(
    path: Path, category: str, params: dict[str, Any], reference: str | None = None
) -> dict[str, Any]:
    """A bought or downloaded model (GLB/glTF/OBJ/FBX) through the same normalize step."""
    meshes = norm.load(path)
    typed = params.get("dims_cm")
    dims, why = norm.target_dims(
        (typed["w"] / 100, typed["d"] / 100, typed["h"] / 100) if typed else None,
        None,
        None,
        category,
    )
    if params.get("keep_size"):  # a model already in metres, at its real size
        dims, why = None, "model"
    scene, decided = norm.normalize(
        meshes, dims, up=params.get("up", "y"), turn=params.get("turn")
    )
    asset_id = params.get("asset_id") or f"imp-{uuid.uuid4().hex[:12]}"
    paths = _save_asset(asset_id, scene)
    item = CatalogItem(
        **paths, size=tuple(decided["size"]), category=category,  # type: ignore[arg-type]
        style_tags=params.get("style_tags", []), source="imported",
        licence=params.get("licence") or "your own model: check its licence",
        provenance=Provenance(reference_image=reference, model=params.get("origin") or path.name),
    )  # fmt: skip
    register(asset_id, item)
    return {"asset_id": asset_id, "dims_from": why, "normalize": decided}


def reorient(asset_id: str, quarter_turns: int) -> dict[str, Any]:
    """The flip control: turn a local asset about y by quarter turns and redraw its symbol."""
    catalog = load_catalog()
    item = catalog.get(asset_id)
    if item is None or not item.glb.startswith("assets/local/"):
        raise ObjectError(f"{asset_id} is not a local asset")
    meshes = norm.load(ASSETS.parent / item.glb)
    w, d, h = item.size
    if quarter_turns % 2:
        w, d = d, w
    scene, decided = norm.normalize(meshes, (w, d, h), turn=quarter_turns % 4)
    paths = _save_asset(asset_id, scene)
    register(
        asset_id, item.model_copy(update={**paths, "size": tuple(decided["size"])})
    )
    return {"asset_id": asset_id, "turn": quarter_turns % 4, "size": decided["size"]}
