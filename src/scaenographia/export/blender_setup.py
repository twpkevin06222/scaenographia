"""Open a variant's .glb in Blender, ready to render: Cycles, AgX, an HDRI and a collection per
room. Runs inside Blender (bpy), not in the project env:

    blender --python src/scaenographia/export/blender_setup.py -- house.glb \\
        [--hdri studio.exr] [--strength 1.0] [--samples 256] [--save house.blend]

Add --background (before --python) to run headless, e.g. to save the .blend for later.
"""
# pyright: basic

import argparse
import sys
from pathlib import Path

import bpy  # type: ignore[import-not-found]


def args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="blender --python blender_setup.py --")
    p.add_argument("glb", type=Path)
    p.add_argument(
        "--hdri", type=Path, help="Equirectangular .hdr/.exr for the world light"
    )
    p.add_argument("--strength", type=float, default=1.0)
    p.add_argument("--samples", type=int, default=256)
    p.add_argument("--save", type=Path, help="Save the set-up scene as this .blend")
    return p.parse_args(argv[argv.index("--") + 1 :] if "--" in argv else [])


def empty_scene() -> None:
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for coll in list(bpy.data.collections):
        bpy.data.collections.remove(coll)


def cycles(scene, samples: int) -> None:
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"):
        try:
            prefs.compute_device_type = kind
        except TypeError:  # not offered by this build
            continue
        prefs.get_devices()
        if any(d.type == kind for d in prefs.devices):
            for d in prefs.devices:
                d.use = d.type == kind
            scene.cycles.device = "GPU"
            return
    scene.cycles.device = "CPU"


def world(scene, hdri: Path | None, strength: float) -> None:
    w = scene.world or bpy.data.worlds.new("World")
    scene.world = w
    w.use_nodes = True
    nodes, links = w.node_tree.nodes, w.node_tree.links
    nodes.clear()
    out = nodes.new("ShaderNodeOutputWorld")
    bg = nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = strength
    links.new(bg.outputs["Background"], out.inputs["Surface"])
    if hdri is not None:
        env = nodes.new("ShaderNodeTexEnvironment")
        env.image = bpy.data.images.load(str(hdri.resolve()), check_existing=True)
        links.new(env.outputs["Color"], bg.inputs["Color"])


def room_collections(scene) -> list[str]:
    """A collection per top-level child of "House" (the rooms and "Outside"), holding all of it."""
    house = bpy.data.objects.get("House")
    made: list[str] = []
    for room in house.children if house else []:
        name = room.name.removeprefix("Room ")
        coll = bpy.data.collections.new(name)
        scene.collection.children.link(coll)
        for obj in [room, *room.children_recursive]:
            for old in list(obj.users_collection):
                old.objects.unlink(obj)
            coll.objects.link(obj)
        made.append(name)
    return made


def main() -> None:
    a = args(sys.argv)
    empty_scene()
    bpy.ops.import_scene.gltf(filepath=str(a.glb.resolve()))
    scene = bpy.context.scene
    cycles(scene, a.samples)
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "None"
    world(scene, a.hdri, a.strength)
    rooms = room_collections(scene)
    cameras = sorted(
        (o for o in scene.objects if o.type == "CAMERA"), key=lambda o: o.name
    )
    if cameras:
        scene.camera = cameras[0]
    if a.save:
        bpy.ops.wm.save_as_mainfile(filepath=str(a.save.resolve()))
    print(f"scaenographia: {len(rooms)} room collections, {len(cameras)} cameras")


if __name__ == "__main__":
    main()
