"""Fetch the CC0 starter catalogue into assets/local/ (gitignored) and catalog.local.json:
Poly Haven furniture (2k textures) for living, bedroom, dining and study, plus bathroom
fixtures from Kenney's Furniture Pack. Each model goes through the same normalize -> symbol ->
thumbnail -> register step as imported models.

    uv run scripts/fetch_catalog.py --list   # what it would fetch, and the download size
    uv run scripts/fetch_catalog.py          # fetch (skips what is already registered)
"""

import argparse
import hashlib
import io
import json
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import trimesh

from scaenographia.objects.catalog import load_catalog
from scaenographia.objects.normalize import size_prior
from scaenographia.objects.pipeline import import_model

API = "https://api.polyhaven.com"
RES = "2k"
POLYHAVEN = {  # Poly Haven model id -> catalogue category: indoor furniture, ~3 styles a category
    # living
    "ArmChair_01": "armchair", "GreenChair_01": "armchair", "modern_arm_chair_01": "armchair",
    "mid_century_lounge_chair": "lounge_chair", "Sofa_01": "sofa", "sofa_02": "sofa",
    "sofa_03": "sofa", "chinese_sofa": "sofa",
    "CoffeeTable_01": "coffee_table", "coffee_table_round_01": "coffee_table",
    "modern_coffee_table_01": "coffee_table", "side_table_01": "side_table",
    "side_table_tall_01": "side_table", "small_wooden_table_01": "side_table",
    "ClassicConsole_01": "console_table", "chinese_console_table": "console_table",
    "Ottoman_01": "stool", "chinese_screen_panels": "screen", "ornate_mirror_01": "mirror",
    "modern_wooden_cabinet": "cabinet", "vintage_cabinet_01": "cabinet",
    # bedroom
    "GothicBed_01": "bed_double", "old_bed_frame": "bed_double", "vintage_day_bed": "bed_single",
    "ClassicNightstand_01": "nightstand", "painted_wooden_nightstand": "nightstand",
    "GothicCommode_01": "dresser", "chinese_commode": "dresser", "drawer_cabinet": "dresser", "GothicCabinet_01": "wardrobe",
    "painted_wooden_cabinet_02": "cabinet",
    # dining
    "dining_table": "dining_table", "WoodenTable_01": "dining_table", "wooden_table_02": "dining_table", "round_wooden_table_01": "dining_table", "dining_chair_02": "dining_chair",
    "WoodenChair_01": "dining_chair",
    "painted_wooden_chair_01": "dining_chair",
    "bar_chair_round_01": "bar_stool", "painted_wooden_bench": "bench",
    "wooden_stool_01": "stool",
    # study
    "metal_office_desk": "desk", "wooden_bookshelf_worn": "bookshelf",
    "wooden_display_shelves_01": "bookshelf", "painted_wooden_shelves": "shelf",
    "Shelf_01": "shelf", "steel_frame_shelves_01": "shelf",
}  # fmt: skip

KENNEY_ZIP = "https://opengameart.org/sites/default/files/kenney_furniturePack.zip"
KENNEY_SHA256 = "68afa4e6dc8a53942379fb47f1e84ec735d46b77bb1c1ceb968e245693dde067"
KENNEY = {
    "toilet": "toilet",
    "bathroomSink": "sink",
    "bathtub": "bathtub",
    "shower": "shower",
}
KENNEY_BYTES = 6_600_000  # the whole pack zip


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "scaenographia-fetch"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def _files(asset: str) -> dict:
    return json.loads(_get(f"{API}/files/{asset}"))["gltf"][RES]["gltf"]


def _size(files: dict) -> int:
    return files["size"] + sum(f["size"] for f in files["include"].values())


def _fetch_polyhaven(
    asset: str, category: str, info: dict, files: dict, tmp: Path
) -> str:
    d = tmp / asset
    for rel, f in [(Path(files["url"]).name, files), *files["include"].items()]:
        dest = (d / rel).resolve()
        if not dest.is_relative_to(d.resolve()):
            raise ValueError(f"{asset}: file path {rel} leaves its folder")
        dest.parent.mkdir(parents=True, exist_ok=True)
        data = _get(f["url"])
        if "md5" in f and hashlib.md5(data).hexdigest() != f["md5"]:
            raise ValueError(f"{asset}: {rel} failed its checksum")
        dest.write_bytes(data)
    glb = d / f"{asset}.glb"
    trimesh.load(d / Path(files["url"]).name, force="scene").export(glb)
    tags = [t for t in info.get("tags", []) if t.isalpha()][:5]
    params = {"asset_id": f"ph-{asset}", "keep_size": True, "style_tags": tags,  # Poly Haven is in metres
              "licence": "CC0 1.0 (Poly Haven)", "origin": f"https://polyhaven.com/a/{asset}"}  # fmt: skip
    done = import_model(glb, category, params)
    size, prior = done["normalize"]["size"], size_prior(category)
    k = (
        sorted(p / v for p, v in zip(prior, size, strict=True))[1] if prior else 1.0
    )  # median axis ratio
    if not 0.4 < k < 2.5:  # not in metres after all (a few are in decimetres or inches)
        params = {
            **params,
            "keep_size": False,
            "dims_cm": {key: v * k * 100 for key, v in zip("wdh", size, strict=True)},
        }
        done = import_model(glb, category, params)
    return done["asset_id"]


def _fetch_kenney(tmp: Path, have: set[str]) -> list[str]:
    data = _get(KENNEY_ZIP)
    if hashlib.sha256(data).hexdigest() != KENNEY_SHA256:
        raise ValueError("Kenney pack: unexpected sha256 (not Furniture Pack 1.0)")
    out = []
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for name, category in KENNEY.items():
            asset_id = f"kenney-{name}"
            if asset_id in have:
                continue
            for ext in ("obj", "mtl"):
                (tmp / f"{name}.{ext}").write_bytes(z.read(f"Models/{name}.{ext}"))
            params = {"asset_id": asset_id, "turn": 2,  # Kenney models face -z; sized by the category prior
                      "licence": "CC0 1.0 (Kenney Furniture Pack)", "origin": KENNEY_ZIP}  # fmt: skip
            out.append(import_model(tmp / f"{name}.obj", category, params)["asset_id"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--list", action="store_true", help="only list what would be fetched"
    )
    args = ap.parse_args()
    have = set(load_catalog())
    infos = json.loads(_get(f"{API}/assets?t=models"))
    todo = [a for a in POLYHAVEN if f"ph-{a}" not in have]
    missing = [a for a in todo if a not in infos]
    if missing:
        print(f"no longer on Poly Haven, skipped: {missing}")
        todo = [a for a in todo if a in infos]
    files = {a: _files(a) for a in todo}
    total = sum(_size(f) for f in files.values())
    for a in todo:
        print(f"  {a:32} {POLYHAVEN[a]:14} {_size(files[a]) / 1e6:6.1f} MB")
    print(f"Poly Haven: {len(todo)} models, {total / 1e6:.0f} MB at {RES}; Kenney bathroom: "
          f"{len(KENNEY)} models from a {KENNEY_BYTES / 1e6:.1f} MB pack")  # fmt: skip
    if args.list:
        return
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        for a in todo:
            try:
                print(
                    "fetched",
                    _fetch_polyhaven(a, POLYHAVEN[a], infos[a], files[a], tmp),
                    flush=True,
                )
            except (
                OSError,
                ValueError,
                KeyError,
            ) as e:  # one bad model shouldn't stop the rest
                print(f"FAILED {a}: {e}", flush=True)
        print("fetched", _fetch_kenney(tmp, have))


if __name__ == "__main__":
    main()
