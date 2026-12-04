# /// script
# requires-python = ">=3.12"
# dependencies = ["trimesh==4.*", "numpy"]
# ///
"""Build assets/models/<category>.glb from Kenney's Furniture Pack (CC0, OBJ + MTL):

    curl -LO https://opengameart.org/sites/default/files/kenney_furniturePack.zip
    uv run scripts/build_assets.py kenney_furniturePack.zip

Runs in its own throwaway env (trimesh is not a project dependency). Each model is put in the
viewer's object frame: metres, y up, origin at the bottom centre, front facing +z (plan local +y).
Kenney models face -z, in units of ~0.2 m. The viewer still fits each model to its object's bbox.
"""

import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import trimesh

ZIP_SHA256 = "68afa4e6dc8a53942379fb47f1e84ec735d46b77bb1c1ceb968e245693dde067"
UNIT = 0.2  # metres per Kenney unit: the sofa comes out ~1.96 m long
OUT = Path(__file__).resolve().parents[1] / "assets" / "models"
SOURCES = {  # catalogue category -> Kenney model
    "sofa": "loungeSofa",
    "armchair": "loungeChair",
    "coffee_table": "tableCoffee",
    "tv_stand": "cabinetTelevision",
    "dining_table": "table",
    "dining_chair": "chair",
    "bed_double": "bedDouble",
    "bed_single": "bedSingle",
    "nightstand": "cabinetBedDrawer",
    "wardrobe": "bookcaseClosedDoors",  # the pack has no wardrobe; a tall closed cabinet stands in
    "desk": "desk",
    "office_chair": "chairDesk",
    "bookshelf": "bookcaseOpen",
    "floor_lamp": "lampRoundFloor",
    "plant": "pottedPlant",
}


def convert(obj: Path) -> trimesh.Scene:
    scene = trimesh.load(obj, force="scene")
    lo, hi = scene.bounds
    to_origin = trimesh.transformations.translation_matrix(
        [-(lo[0] + hi[0]) / 2, -lo[1], -(lo[2] + hi[2]) / 2]
    )
    turn = trimesh.transformations.rotation_matrix(np.pi, [0, 1, 0])  # face +z
    scene.apply_transform(trimesh.transformations.scale_matrix(UNIT) @ turn @ to_origin)
    return scene


def main(zip_path: Path) -> None:
    import hashlib

    digest = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    if digest != ZIP_SHA256:
        sys.exit(
            f"{zip_path}: sha256 {digest} is not the Furniture Pack 1.0 this script was written for"
        )
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(zip_path) as z:
        z.extractall(tmp)
        for category, name in SOURCES.items():
            scene = convert(Path(tmp) / "Models" / f"{name}.obj")
            (OUT / f"{category}.glb").write_bytes(scene.export(file_type="glb"))
            size = scene.bounds[1] - scene.bounds[0]
            print(
                f"{category:13s} <- {name:20s} {size[0]:.2f} x {size[2]:.2f} m, {size[1]:.2f} m high"
            )
        (OUT / "LICENSE-Kenney.txt").write_bytes(z.read("License.txt"))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
