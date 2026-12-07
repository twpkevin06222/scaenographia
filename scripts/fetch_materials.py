"""Fetch the CC0 PBR material starter set into assets/materials/ and materials.local.json (both
gitignored): woods, tiles, stone, concrete, plaster, fabrics and metals from ambientCG and Poly
Haven, at 1K. Plaster also comes tinted in 8 colours, made here from one fetched plaster (no
extra download). Each material gets its mean colour (what the style mapper matches on).

    uv run scripts/fetch_materials.py --list   # what it would fetch, and the download size
    uv run scripts/fetch_materials.py          # fetch (skips what is already registered)
"""

import argparse
import hashlib
import io
import json
import subprocess
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from scaenographia.scene.models import Material, MaterialMaps
from scaenographia.styling.colour import rgb_to_hex
from scaenographia.styling.library import LOCAL_MATERIALS, load_materials

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "materials"
UA = "scaenographia-fetch"
ACG_API = "https://ambientcg.com/api/v2/full_json"
PH_API = "https://api.polyhaven.com"

# id -> (name, tags: kind first, colour and pattern words after; metres one repeat covers)
AMBIENTCG = {
    "WoodFloor051": ("Light oak planks", ["wood", "oak", "light", "plank", "floor"], 2.0),
    "WoodFloor064": ("Dark parquet", ["wood", "dark", "parquet", "herringbone", "floor"], 1.5),
    "WoodFloor062": ("Beige parquet", ["wood", "beige", "parquet", "floor"], 1.5),
    "Wood049": ("Brown furniture wood", ["wood", "brown", "walnut", "grain"], 1.0),
    "Tiles036": ("White subway tile", ["tile", "ceramic", "white", "subway", "gloss"], 0.6),
    "Tiles032": ("Green glazed tile", ["tile", "ceramic", "green", "gloss"], 0.6),
    "Tiles035": ("Dark blue tile", ["tile", "ceramic", "blue", "dark", "gloss"], 0.6),
    "Tiles107": ("White square tile", ["tile", "ceramic", "white", "square"], 1.0),
    "Tiles138": ("Black square tile", ["tile", "stone", "black", "square"], 1.0),
    "Tiles143": ("Limestone tile", ["tile", "stone", "beige", "limestone"], 1.5),
    "Tiles040": ("White terrazzo tile", ["tile", "stone", "white", "terrazzo"], 1.0),
    "Marble012": ("Grey marble", ["stone", "marble", "grey", "gloss"], 2.0),
    "Marble016": ("Black marble", ["stone", "marble", "black", "gloss"], 2.0),
    "Marble021": ("White marble", ["stone", "marble", "white", "gloss"], 2.0),
    "Travertine009": ("Beige travertine", ["stone", "travertine", "beige"], 2.0),
    "Concrete034": ("Smooth light concrete", ["concrete", "plaster", "grey", "light", "matte"], 2.0),
    "Concrete046": ("Grey concrete wall", ["concrete", "grey", "matte"], 2.0),
    "Concrete048": ("Beige concrete floor", ["concrete", "beige", "floor"], 2.0),
    "Plaster001": ("Modern plaster", ["plaster", "white", "matte"], 2.0),
    "PaintedPlaster017": ("Painted plaster", ["plaster", "paint", "white", "matte"], 2.0),
    "Carpet016": ("Beige carpet", ["fabric", "carpet", "beige", "textured"], 1.0),
    "Fabric086": ("Woven fabric", ["fabric", "woven", "textured"], 0.5),
    "Leather037": ("Dark brown leather", ["leather", "brown", "dark"], 0.5),
    "Metal049A": ("Clean silver metal", ["metal", "silver", "steel", "satin"], 1.0),
    "Metal048A": ("Brass", ["metal", "gold", "brass", "satin"], 1.0),
    "Metal009": ("Brushed steel", ["metal", "steel", "silver", "brushed"], 1.0),
}  # fmt: skip
POLYHAVEN = {
    "laminate_floor_02": ("Oak laminate", ["wood", "oak", "plank", "floor"]),
    "oak_veneer_01": ("Oak veneer", ["wood", "oak", "light", "veneer"]),
    "dark_wood": ("Dark wood", ["wood", "dark", "walnut"]),
    "kitchen_wood": ("Kitchen wood", ["wood", "brown"]),
    "wood_floor": ("Wood floor", ["wood", "plank", "floor"]),
    "marble_01": ("Marble tile", ["stone", "marble", "white", "tile"]),
    "beige_wall_001": ("Beige wall plaster", ["plaster", "beige", "matte"]),
    "white_plaster_02": ("White plaster", ["plaster", "white", "matte"]),
    "grey_plaster": ("Grey plaster", ["plaster", "grey", "matte"]),
    "floor_tiles_06": ("Floor tiles", ["tile", "ceramic", "floor"]),
    "concrete_floor_02": ("Concrete floor", ["concrete", "grey", "floor"]),
    "leather_white": ("White leather", ["leather", "white"]),
    "brown_leather": ("Brown leather", ["leather", "brown"]),
    "denmin_fabric_02": ("Denim", ["fabric", "denim", "blue", "textured"]),
}  # fmt: skip
TINT_BASE = "white_plaster_02"
TINTS = {  # plaster in 8 colours: the base plaster's texture, recoloured to these means
    "warm-white": "#ece4d6", "greige": "#c9bfb1", "sand": "#d8c3a0", "sage": "#a9b49c",
    "terracotta": "#c27a5a", "dusty-blue": "#9aaab8", "clay-pink": "#d4a99a", "charcoal": "#4a4a48",
}  # fmt: skip


def _get(url: str) -> bytes:
    """curl, with retries: ambientCG's server drops connections now and then."""
    out = subprocess.run(["curl", "-sfL", "--retry", "4", "--compressed", "-A", UA, url],
                         capture_output=True, check=True)  # fmt: skip
    return out.stdout


def _acg(ids: list[str]) -> dict[str, tuple[str, int]]:
    """ambientCG id -> (1K-JPG zip URL, bytes)."""
    found = {}
    for i in range(0, len(ids), 20):
        d = json.loads(
            _get(
                f"{ACG_API}?id={','.join(ids[i : i + 20])}&include=downloadData&limit=20"
            )
        )
        for a in d["foundAssets"]:
            for cat in a["downloadFolders"]["default"][
                "downloadFiletypeCategories"
            ].values():
                for f in cat["downloads"]:
                    if f["attribute"] == "1K-JPG":
                        found[a["assetId"]] = (f["fullDownloadPath"], f["size"])
    return found


PH_MAPS = {
    "Diffuse": "base_color",
    "nor_gl": "normal",
    "arm": "arm",
}  # arm: AO, rough, metal


def _ph(asset: str) -> tuple[dict[str, dict], float]:
    files = json.loads(_get(f"{PH_API}/files/{asset}"))
    info = json.loads(_get(f"{PH_API}/info/{asset}"))
    size_m = max(info.get("dimensions") or [1000]) / 1000
    return {k: files[k]["1k"]["jpg"] for k in PH_MAPS}, size_m


def _mean(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), float).reshape(-1, 3).mean(0)


def _register(mid: str, name: str, tags: list[str], uv: float, maps: MaterialMaps, licence: str, source: str,
              rough: float | None, metal: float | None) -> Material:  # fmt: skip
    base = ROOT / (maps.base_color or "")
    finish = (
        "gloss"
        if (rough or 0.8) < 0.3
        else "satin"
        if (rough or 0.8) < 0.6
        else "matte"
    )
    return Material(
        id=mid, name=name, kind="pbr", base_color=rgb_to_hex(_mean(base)), maps=maps,
        roughness=round(rough if rough is not None else 0.8, 3), metalness=round(metal or 0.0, 3),
        uv_scale_m=uv, tags=list(dict.fromkeys([*tags, finish])), licence=licence, source=source,
    )  # fmt: skip


def _channel_mean(path: Path, channel: int) -> float:
    return float(
        np.asarray(Image.open(path).convert("RGB"), float)[..., channel].mean() / 255
    )


def fetch_acg(asset: str, url: str) -> Material:
    d = OUT / f"acg-{asset}"
    d.mkdir(parents=True, exist_ok=True)
    want = {"_Color.": "base_color", "_NormalGL.": "normal", "_Roughness.": "roughness",
            "_Metalness.": "metalness", "_AmbientOcclusion.": "ao"}  # fmt: skip
    maps: dict[str, str] = {}
    with zipfile.ZipFile(io.BytesIO(_get(url))) as z:
        for name in z.namelist():
            for part, key in want.items():
                if part in name and name.endswith(".jpg") and "/" not in name:
                    (d / f"{key}.jpg").write_bytes(z.read(name))
                    maps[key] = str((d / f"{key}.jpg").relative_to(ROOT))
    if "base_color" not in maps:
        raise ValueError(f"{asset}: no colour map in the zip")
    name, tags, uv = AMBIENTCG[asset]
    rough = _channel_mean(ROOT / maps["roughness"], 0) if "roughness" in maps else None
    metal = _channel_mean(ROOT / maps["metalness"], 0) if "metalness" in maps else None
    return _register(f"acg-{asset}", name, tags, uv, MaterialMaps(**maps), "CC0 1.0 (ambientCG)",
                     f"https://ambientcg.com/view?id={asset}", rough, metal)  # fmt: skip


def fetch_ph(asset: str, files: dict[str, dict], size_m: float) -> Material:
    d = OUT / f"ph-{asset}"
    d.mkdir(parents=True, exist_ok=True)
    paths = {}
    for key, f in files.items():
        data = _get(f["url"])
        if "md5" in f and hashlib.md5(data).hexdigest() != f["md5"]:
            raise ValueError(f"{asset}: {key} failed its checksum")
        path = d / f"{PH_MAPS[key]}.jpg"
        path.write_bytes(data)
        paths[PH_MAPS[key]] = str(path.relative_to(ROOT))
    arm = paths.pop("arm")  # glTF packing: R occlusion, G roughness, B metalness
    maps = MaterialMaps(**paths, ao=arm, roughness=arm, metalness=arm)
    name, tags = POLYHAVEN[asset]
    return _register(f"ph-{asset}", name, tags, size_m, maps, "CC0 1.0 (Poly Haven)",
                     f"https://polyhaven.com/a/{asset}", _channel_mean(ROOT / arm, 1),
                     _channel_mean(ROOT / arm, 2))  # fmt: skip


def tint(base: Material, key: str, colour: str) -> Material:
    """The base plaster recoloured: its texture scaled per channel so its mean is `colour`."""
    src = ROOT / (base.maps.base_color or "")
    img = np.asarray(Image.open(src).convert("RGB"), float)
    want = np.array([int(colour[i : i + 2], 16) for i in (1, 3, 5)], float)
    out = OUT / f"plaster-{key}"
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(
        np.clip(img * want / img.reshape(-1, 3).mean(0), 0, 255).astype(np.uint8)
    ).save(out / "base_color.jpg", quality=92)
    maps = base.maps.model_copy(
        update={"base_color": str((out / "base_color.jpg").relative_to(ROOT))}
    )
    tags = ["plaster", "paint", key.split("-")[-1], "matte", "tinted"]
    return base.model_copy(update={
        "id": f"plaster-{key}", "name": f"{key.replace('-', ' ').capitalize()} plaster",
        "maps": maps, "base_color": colour, "tags": tags,
        "source": f"{base.source} (tinted here)",
    })  # fmt: skip


def _save(materials: list[Material]) -> None:
    raw = json.loads(LOCAL_MATERIALS.read_text()) if LOCAL_MATERIALS.exists() else {}
    raw.update({m.id: m.model_dump(mode="json") for m in materials})
    LOCAL_MATERIALS.write_text(json.dumps(raw, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--list", action="store_true", help="only list what would be fetched"
    )
    args = ap.parse_args()
    have = set(load_materials())
    acg_todo = [a for a in AMBIENTCG if f"acg-{a}" not in have]
    ph_todo = [a for a in POLYHAVEN if f"ph-{a}" not in have]
    acg = _acg(acg_todo) if acg_todo else {}
    ph = {a: _ph(a) for a in ph_todo}
    missing = [a for a in acg_todo if a not in acg]
    if missing:
        print(f"no longer on ambientCG, skipped: {missing}")
    total = 0
    for a in acg_todo:
        if a in acg:
            total += acg[a][1]
            print(f"  ambientCG  {a:22} {AMBIENTCG[a][0]:24} {acg[a][1] / 1e6:5.1f} MB")
    for a, (files, size_m) in ph.items():
        n = sum(f["size"] for f in files.values())
        total += n
        print(
            f"  Poly Haven {a:22} {POLYHAVEN[a][0]:24} {n / 1e6:5.1f} MB  ({size_m:g} m repeat)"
        )
    print(f"{len(acg)} ambientCG + {len(ph)} Poly Haven materials, {total / 1e6:.0f} MB at 1K; plus "
          f"{len(TINTS)} plaster colours made locally from {TINT_BASE}")  # fmt: skip
    if args.list:
        return
    done: list[Material] = []
    for a in acg_todo:
        if a in acg:
            try:
                done.append(fetch_acg(a, acg[a][0]))
                print("fetched", done[-1].id, done[-1].base_color, flush=True)
            except (
                OSError,
                ValueError,
                KeyError,
                subprocess.CalledProcessError,
                zipfile.BadZipFile,
            ) as e:
                print(f"FAILED {a}: {e}", flush=True)
    for a, (files, size_m) in ph.items():
        try:
            done.append(fetch_ph(a, files, size_m))
            print("fetched", done[-1].id, done[-1].base_color, flush=True)
        except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as e:
            print(f"FAILED {a}: {e}", flush=True)
    _save(done)
    base = load_materials().get(f"ph-{TINT_BASE}")
    if base:
        _save([tint(base, k, c) for k, c in TINTS.items()])
        print(f"made {len(TINTS)} plaster colours")


if __name__ == "__main__":
    main()
