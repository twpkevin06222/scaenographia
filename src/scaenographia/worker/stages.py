"""Stage registry: name -> callable(project_id, params) -> JSON-able result.

Stages are pure: they read data/<project_id>/ inputs and write outputs there.
"""

import json
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from scaenographia import scene_store, variant_store
from scaenographia.ichnographia import segmenter
from scaenographia.objects import pipeline as objects
from scaenographia.objects import retrieval as object_retrieval
from scaenographia.objects import segment as object_segment
from scaenographia.reconstruction import calibrate as calibration
from scaenographia.reconstruction import (
    mast3r_slam,
    roomplan,
    spatiallm_layout,
    vggt_recon,
)
from scaenographia.reconstruction import splat as splatting
from scaenographia.reconstruction.register import RegistrationRejected, register_scene
from scaenographia.render import bake, diffusion
from scaenographia.render.passes import load_passes
from scaenographia.scene.legacy import Scene
from scaenographia.storage import find_input, project_dir
from scaenographia.worker.models import models
from scaenographia.worker.progress import report

Stage = Callable[[str, dict[str, Any]], Any]
STAGES: dict[str, Stage] = {}
HEAVY_STAGES: set[str] = set()  # big GPU models: the vLLM server sleeps while these run


def stage(name: str, heavy: bool = False) -> Callable[[Stage], Stage]:
    def register(fn: Stage) -> Stage:
        STAGES[name] = fn
        if heavy:
            HEAVY_STAGES.add(name)
        return fn

    return register


def _require_input(project_id: str, stem: str) -> Path:
    path = find_input(project_id, stem)
    if path is None:
        raise FileNotFoundError(f"no {stem} uploaded for project {project_id}")
    return path


@stage("vectorize_floorplan")
def vectorize_floorplan(project_id: str, params: dict[str, Any]) -> dict[str, Any]:
    """inputs/floorplan.* -> a new scene version (walls, openings, rooms) with CubiCasa5k.
    Params: metres_per_px (default 0.01, the editor's scale before calibration), wall_height (2.6)."""
    path = _require_input(project_id, "floorplan")
    try:
        img = Image.open(path).convert("RGBA")
        # Flatten onto white: a transparent background would otherwise turn black.
        rgb = np.asarray(
            Image.alpha_composite(Image.new("RGBA", img.size, "white"), img).convert(
                "RGB"
            )
        )
    except OSError as e:
        raise ValueError(f"{path.name} is not a readable image: {e}") from e
    report(0.1, "segmenting")
    model = models.get("cubicasa5k", segmenter.load_model)
    work, factor = segmenter.normalise_scale(
        rgb
    )  # coordinates scale back via metres_per_px
    scene = segmenter.to_scene(
        *segmenter.predict(model, work),
        metres_per_px=float(params.get("metres_per_px", 0.01)) * factor,
        wall_height=float(params.get("wall_height", 2.6)),
    )
    version = scene_store.save_scene(project_id, scene, "vectorize_floorplan")
    return {
        "walls": len(scene.walls), "openings": len(scene.openings), "rooms": len(scene.rooms),
        "scene_version": version,
    }  # fmt: skip


def sharpness(path: Path) -> float:
    """Variance of the 4-neighbour Laplacian of the greyscale image; low means blurry."""
    g = np.asarray(Image.open(path).convert("L"), dtype=np.float32)
    lap = g[1:-1, :-2] + g[1:-1, 2:] + g[:-2, 1:-1] + g[2:, 1:-1] - 4 * g[1:-1, 1:-1]
    return float(lap.var())


@stage("extract_frames")
def extract_frames(project_id: str, params: dict[str, Any]) -> dict[str, Any]:
    """Sample the video at `fps` (default 2), then drop frames whose sharpness is below
    `min_sharpness_ratio` (default 0.5) of the median: relative, so it works at any resolution.
    `start` / `end` (seconds) keep only part of the video, e.g. to cut street or garden footage."""
    video = _require_input(project_id, "video")
    fps = float(params.get("fps", 2))
    start = float(params.get("start", 0))
    window = ["-ss", str(start)] + (
        ["-to", str(float(params["end"]))] if "end" in params else []
    )
    ratio = float(params.get("min_sharpness_ratio", 0.5))
    frames_dir = project_dir(project_id) / "frames"
    shutil.rmtree(frames_dir, ignore_errors=True)  # rerunning replaces earlier frames
    frames_dir.mkdir(parents=True)

    report(0.0, "ffmpeg")
    subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", *window, "-i", str(video),
         "-vf", f"fps={fps}", "-q:v", "2", str(frames_dir / "%06d.jpg")],
        check=True,
    )  # fmt: skip
    paths = sorted(frames_dir.glob("*.jpg"))
    if not paths:
        raise RuntimeError(
            f"ffmpeg produced no frames from {video.name} (check start/end)"
        )

    scores = []
    for i, p in enumerate(paths):
        scores.append(sharpness(p))
        report(0.5 + 0.5 * (i + 1) / len(paths), "blur filter")
    threshold = ratio * float(np.median(scores))

    kept, dropped = [], []
    for i, (p, s) in enumerate(zip(paths, scores, strict=True)):
        entry = {"file": p.name, "t": start + i / fps, "sharpness": s}
        if s >= threshold:
            kept.append(entry)
        else:
            dropped.append(entry)
            p.unlink()
    index = {
        "fps": fps,
        "start": start,
        "threshold": threshold,
        "frames": kept,
        "dropped": dropped,
    }
    (frames_dir / "index.json").write_text(json.dumps(index, indent=2))
    return {"kept": len(kept), "dropped": len(dropped)}


@stage("reconstruct", heavy=True)
def reconstruct(project_id: str, params: dict[str, Any]) -> dict[str, Any]:
    """Keyframes -> recon/poses.json (COLMAP-style) + recon/points.ply.
    method: "vggt" (all frames jointly, in overlapping chunks), "mast3r_slam" (tracking with loop
    closure, keyframes only), or "auto" (default): MASt3R-SLAM when the clip is longer than one
    chunk (VGGT's chunk seams bend long walkthroughs) and the frames are a continuous stream, else
    VGGT. SLAM tracks frame to frame, so it needs extract_frames with fps 10 and
    min_sharpness_ratio 0: on the default 2 fps sharp-only frames it loses track at the first
    dropped blur run and never recovers. Peak VRAM and runtime are logged
    in poses.json and the result. Params: chunk_size, overlap, conf_percentile (default 50; VGGT),
    max_points (default 2,000,000)."""
    root = project_dir(project_id)
    index_path = root / "frames" / "index.json"
    if not index_path.exists():
        raise FileNotFoundError(
            f"no keyframes for project {project_id}: run extract_frames first"
        )
    frames = json.loads(index_path.read_text())["frames"]
    paths = [root / "frames" / f["file"] for f in frames]
    if len(paths) < 2:
        raise ValueError(f"VGGT needs at least 2 keyframes, got {len(paths)}")
    chunk = int(params.get("chunk_size", vggt_recon.DEFAULT_CHUNK))
    overlap = int(params.get("overlap", vggt_recon.DEFAULT_OVERLAP))
    max_points = int(params.get("max_points", 2_000_000))
    method = str(params.get("method", "auto"))
    gap = float(np.diff([f["t"] for f in frames]).max())
    continuous = gap <= mast3r_slam.MAX_GAP_S
    if method == "auto":
        method = "mast3r_slam" if len(paths) > chunk and continuous else "vggt"
    if method == "mast3r_slam" and not continuous:
        raise ValueError(
            f"MASt3R-SLAM needs a continuous stream but the keyframes have a {gap:.1f} s gap: "
            "run extract_frames with fps 10 and min_sharpness_ratio 0, or use method vggt"
        )
    progress = lambda p, m: report(0.9 * p, m)

    if method == "vggt":
        model = models.get("vggt", vggt_recon.load_model)
        result, cost = mast3r_slam.timed(lambda: vggt_recon.reconstruct(
            paths, lambda p: vggt_recon.run_chunk(model, p), chunk, overlap, progress))  # fmt: skip
        sizes = [Image.open(p).size for p in paths]
        intrinsics = [
            vggt_recon.to_image_intrinsics(k, w, h)
            for k, (w, h) in zip(result["intrinsics"], sizes, strict=True)
        ]
        meta = {
            "model": vggt_recon.checkpoint(),
            "chunk_size": chunk,
            "overlap": overlap,
        }
        xyz, rgb = vggt_recon.select_points(
            result, float(params.get("conf_percentile", 50)), max_points
        )
    elif method == "mast3r_slam":
        model = models.get("mast3r", mast3r_slam.load_model)
        result, cost = mast3r_slam.timed(
            lambda: mast3r_slam.run(paths, model, progress)
        )
        paths = [paths[i] for i in result["keyframes"]]  # SLAM poses only its keyframes
        sizes = [Image.open(p).size for p in paths]
        intrinsics = list(result["intrinsics"])
        meta = {"model": mast3r_slam.STEM, **result["stats"]}
        xyz, rgb = result["points"], result["colors"]
        if len(xyz) > max_points:
            idx = np.random.default_rng(0).choice(len(xyz), max_points, replace=False)
            xyz, rgb = xyz[idx], rgb[idx]
    else:
        raise ValueError(f"unknown method {method!r}: auto, vggt or mast3r_slam")

    report(0.9, "writing outputs")
    out = root / "recon"
    out.mkdir(exist_ok=True)
    vggt_recon.write_poses(out / "poses.json", [p.name for p in paths], sizes, result["extrinsics"],
                           intrinsics, {"method": method, **meta, **cost, "frames_in": len(frames)})  # fmt: skip
    vggt_recon.write_ply(out / "points.ply", xyz, rgb)
    return {
        "method": method,
        "frames": len(paths),
        "points": len(xyz),
        **cost,
        "poses": "recon/poses.json",
        "cloud": "recon/points.ply",
    }


@stage("layout", heavy=True)
def layout(project_id: str, params: dict[str, Any]) -> dict[str, Any]:
    """recon/points.ply + poses.json -> layout/points_z_up.ply (gravity-aligned, metres) and
    layout/layout.json (walls, doors, windows, boxes) with SpatialLM.
    Params: camera_height (m, default 1.5) or metres_per_unit, detect_type (all|arch|object),
    categories, seed (default 1), max_points (default 300,000; SpatialLM's VRAM grows with it)."""
    root = project_dir(project_id)
    ply, poses = root / "recon" / "points.ply", root / "recon" / "poses.json"
    if not (ply.exists() and poses.exists()):
        raise FileNotFoundError(
            f"no reconstruction for project {project_id}: run reconstruct first"
        )
    report(0.0, "gravity alignment")
    xyz, rgb = spatiallm_layout.read_ply(ply)
    centres, up = spatiallm_layout.camera_centres_and_up(json.loads(poses.read_text()))
    m = spatiallm_layout.align(
        xyz, centres, up,
        camera_height=float(params.get("camera_height", 1.5)),
        metres_per_unit=params.get("metres_per_unit"),
        normals_fn=lambda p: spatiallm_layout.open3d_normals(p, float(np.ptp(p, axis=0).max()) / 200),
    )  # fmt: skip
    aligned = xyz @ m[:3, :3].T + m[:3, 3]
    out = root / "layout"
    out.mkdir(exist_ok=True)
    vggt_recon.write_ply(out / "points_z_up.ply", aligned, rgb)

    report(0.2, "SpatialLM")
    tokenizer, model = models.get("spatiallm", spatiallm_layout.load_model)
    detect_type = params.get("detect_type", "all")
    # 1, not 0: on the bottom-floor retake, seed 0 cut the front wall short and failed registration.
    seed = int(params.get("seed", 1))
    result, text, n_points, used_seed = spatiallm_layout.detect(
        tokenizer,
        model,
        aligned,
        rgb,
        detect_type,
        params.get("categories"),
        seed,
        max_points=int(params.get("max_points", spatiallm_layout.MAX_POINTS)),
    )
    entities = spatiallm_layout.layout_to_json(result)
    spatiallm_layout.write_layout(
        out / "layout.json", entities, m,
        {"model": spatiallm_layout.CHECKPOINT, "detect_type": detect_type, "seed": used_seed,
         "points_in": n_points, "raw": text},
    )  # fmt: skip
    return {k: len(v) for k, v in entities.items()} | {"layout": "layout/layout.json"}


PREVIEW_POINTS = 200_000


def _bake_splat(root: Path, t_video_to_plan) -> bool:
    """scene/splat.ply: the recon-frame splat moved to where the viewer draws the registered capture."""
    raw = root / "recon" / "splat.ply"
    if not raw.exists():
        return False
    m = splatting.viewer_matrix(t_video_to_plan)
    splatting.write_splat(
        root / "scene" / "splat.ply", splatting.bake(splatting.read_splat(raw), m)
    )
    # The splat is sharp only near the cameras that made it, so the viewer walks at the filmed
    # height and starts from the middle keyframe, facing the way it filmed.
    images = json.loads((root / "recon" / "poses.json").read_text())["images"]
    q = np.array([im["qvec"] for im in images])
    r = splatting._quat_to_mat(q)  # world -> camera
    centres = -np.einsum("nji,nj->ni", r, np.array([im["tvec"] for im in images]))
    forward = r[:, 2, :]  # camera +z (OpenCV) in the recon frame
    i = len(images) // 2
    start = m[:3, :3] @ centres[i] + m[:3, 3]
    toward = start + m[:3, :3] @ forward[i]
    eye = float(np.median(centres @ m[:3, :3].T + m[:3, 3], axis=0)[1])
    (root / "scene" / "splat.json").write_text(json.dumps(
        {"camera_height": eye, "start": start.tolist(), "toward": toward.tolist()}
    ))  # fmt: skip
    return True


@stage("splat", heavy=True)
def splat(project_id: str, params: dict[str, Any]) -> dict[str, Any]:
    """Keyframes + recon/poses.json + recon/points.ply -> recon/splat.ply, a Gaussian splat for the
    photoreal view (fitted with gsplat, no pretrained weights), and scene/splat.ply placed on the
    plan if register has run. Params: iterations (default 7000), max_side (training image size,
    default 1280 px), init_points (default 300,000), seed (0), depth_weight (default 0.1: how hard
    the splat's depth is held to the point cloud's; 0 turns it off)."""
    root = project_dir(project_id)
    if not (
        (root / "recon" / "poses.json").exists()
        and (root / "recon" / "points.ply").exists()
    ):
        raise FileNotFoundError(
            f"no reconstruction for project {project_id}: run reconstruct first"
        )
    report(0.0, "loading keyframes")
    images, viewmats, ks = splatting.load_views(root, int(params.get("max_side", 1280)))
    xyz, rgb = spatiallm_layout.read_ply(root / "recon" / "points.ply")
    seed = int(params.get("seed", 0))
    keep = np.random.default_rng(seed).permutation(len(xyz))[
        : int(params.get("init_points", 300_000))
    ]
    report(0.03, "depth targets")
    depths = splatting.depth_targets(viewmats, ks, [im.shape[:2] for im in images], xyz)
    s = splatting.train(
        images, viewmats, ks, xyz[keep], rgb[keep], int(params.get("iterations", 7000)),
        lambda p, m: report(0.05 + 0.9 * p, m), seed,
        depths=depths, depth_weight=float(params.get("depth_weight", 0.1)),
    )  # fmt: skip
    splatting.write_splat(root / "recon" / "splat.ply", s)
    capture = scene_store.load_scene(project_id).capture
    placed = capture is not None and _bake_splat(root, capture.T_video_to_plan)
    return {
        "gaussians": len(s["x"]), "frames": len(images),
        "splat": "scene/splat.ply" if placed else "recon/splat.ply (run register to place it)",
    }  # fmt: skip


@stage("register")
def register(project_id: str, params: dict[str, Any]) -> dict[str, Any]:
    """Register the video to the floor plan: a new scene version gains capture (T_video_to_plan,
    camera trajectory) and SpatialLM's boxes as "video" objects; metrics go to
    scene/registration.json. Params: min_inliers (default 0.5, of video walls inside the plan's outline),
    min_cameras_inside (default 0.8), max_outside (default 0.5, share of video walls outside the plan)."""
    root = project_dir(project_id)
    layout_path = root / "layout" / "layout.json"
    poses_path, index_path = (
        root / "recon" / "poses.json",
        root / "frames" / "index.json",
    )
    plan = scene_store.load_scene(project_id)
    if not plan.walls:
        raise FileNotFoundError(
            f"no plan walls for project {project_id}: run vectorize_floorplan first"
        )
    if not layout_path.exists():
        raise FileNotFoundError(
            f"no layout/layout.json for project {project_id}: run layout first"
        )
    poses = json.loads(poses_path.read_text())
    times = {f["file"]: f["t"] for f in json.loads(index_path.read_text())["frames"]}
    centres, _ = spatiallm_layout.camera_centres_and_up(poses)
    report = root / "scene" / "registration.json"  # the editor's fit check reads this
    try:
        scene, fit = register_scene(
            plan,
            json.loads(layout_path.read_text()),
            centres, [i["name"] for i in poses["images"]], times,
            min_inliers=float(params.get("min_inliers", 0.5)),
            min_cameras_inside=float(params.get("min_cameras_inside", 0.8)),
            max_outside=float(params.get("max_outside", 0.5)),
        )  # fmt: skip
    except RegistrationRejected as e:
        report.write_text(json.dumps(e.fit | {"accepted": False, "reason": str(e)}))
        raise
    scene = Scene.model_validate(scene.model_dump())  # model_copy skips validation
    cloud = root / "recon" / "points.ply"
    if cloud.exists():  # light copy for the viewer, still in the recon frame: it applies T_video_to_plan
        xyz, rgb = spatiallm_layout.read_ply(cloud)
        keep = np.random.default_rng(0).permutation(len(xyz))[:PREVIEW_POINTS]
        vggt_recon.write_ply(
            root / "scene" / "points_preview.ply", xyz[keep], rgb[keep]
        )
    scene_store.save_scene(project_id, scene, "register")
    _bake_splat(
        root, scene.capture.T_video_to_plan
    )  # keep a fitted splat on the new registration
    report.write_text(json.dumps(fit | {"accepted": True, "reason": None}))
    metrics = {
        k: v
        for k, v in fit.items()
        if k not in ("video_walls", "video_openings", "cameras")
    }
    return metrics | {"objects": sum(o.source == "video" for o in scene.objects)}


@stage("calibrate")
def calibrate(project_id: str, params: dict[str, Any]) -> dict[str, Any]:
    """Check the design base's dimensions against a survey of the built house: register it,
    measure walls, ceilings and openings, and write calibration/calibration.json for the review
    panel (plus the registered cloud, calibration/points_plan.ply). Nothing is changed until the
    user accepts differences (POST .../calibration/accept).
    Params: source "video" (layout/layout.json, layout/points_z_up.ply, recon/poses.json) or
    "roomplan" (inputs/roomplan.usdz); base_version (default the latest); front_door (bool: the
    walkthrough starts at the front door); pairs [[[x, y], [x, y]], ...] (2-3 points picked on
    the previous calibration's survey overlay -> where they belong on the plan)."""
    root = project_dir(project_id)
    versions = variant_store.base_versions(project_id)
    if not versions:
        raise FileNotFoundError("no design base: start one in the design editor first")
    version = int(params.get("base_version", versions[-1]))
    base = variant_store.load_base(project_id, version)
    source = str(params.get("source", "video"))
    cloud, rgb, cameras, start = None, None, [], None
    if source == "roomplan":
        usdz = find_input(project_id, "roomplan")
        if usdz is None:
            raise FileNotFoundError(
                "no inputs/roomplan.usdz: upload a RoomPlan scan first"
            )
        survey = roomplan.load_roomplan(usdz)
    elif source == "video":
        layout_path = root / "layout" / "layout.json"
        if not layout_path.exists():
            raise FileNotFoundError(
                f"no layout/layout.json for project {project_id}: run layout first"
            )
        survey = json.loads(layout_path.read_text())
        if (ply := root / "layout" / "points_z_up.ply").exists():
            cloud, rgb = spatiallm_layout.read_ply(ply)
        poses_path, index_path = (
            root / "recon" / "poses.json",
            root / "frames" / "index.json",
        )
        if poses_path.exists() and index_path.exists():
            poses = json.loads(poses_path.read_text())
            times = {
                f["file"]: f["t"] for f in json.loads(index_path.read_text())["frames"]
            }
            centres, _ = spatiallm_layout.camera_centres_and_up(poses)
            xyz = (
                np.c_[centres, np.ones(len(centres))]
                @ np.array(survey["recon_to_layout"]).T
            )
            names = [i["name"] for i in poses["images"]]
            cameras = [
                (float(x), float(y), times.get(n, 0.0), n)
                for (x, y, *_), n in zip(xyz, names, strict=True)
            ]
            cameras.sort(key=lambda c: c[2])
        if params.get("front_door"):
            if not cameras:
                raise ValueError(
                    "the front-door hint needs the camera path (recon/poses.json)"
                )
            start = np.array(cameras[0][:2])
    else:
        raise ValueError(f"unknown source {source!r}: video or roomplan")
    pairs = None
    if params.get("pairs"):
        prev = calibration.load(project_id)
        fit = prev.fit
        prev_params = (fit.scale, np.radians(fit.yaw_deg), np.array(fit.translation))
        picked = np.array(params["pairs"], float).reshape(-1, 2, 2)
        pairs = calibration.to_survey(prev_params, picked[:, 0]), picked[:, 1]
    cal, plan_cloud = calibration.calibrate(
        base, version, survey, source, cloud, cameras, start, pairs
    )  # type: ignore[arg-type]
    if plan_cloud is not None:
        keep = np.random.default_rng(0).permutation(len(plan_cloud))[:500_000]
        out = root / calibration.CLOUD
        out.parent.mkdir(exist_ok=True)
        colours = (
            rgb[keep] if rgb is not None else np.full((len(keep), 3), 160, np.uint8)
        )
        vggt_recon.write_ply(out, plan_cloud[keep], colours)
        cal.cloud = calibration.CLOUD
    calibration.save(project_id, cal)
    return {
        "reliable": cal.fit.reliable, "reason": cal.fit.reason, "inlier_ratio": cal.fit.inlier_ratio,
        "measurements": len(cal.measurements), "differences": sum(m.differs for m in cal.measurements),
        "calibration": calibration.FILE,
    }  # fmt: skip


# Reference image -> object (objects/pipeline.py) ------------------------------------------


@stage("segment_reference", heavy=True)
def segment_reference(project_id: str, params: dict[str, Any]) -> dict[str, Any]:
    """Cut an object out of a reference image. Params: reference_id, and point [x, y] and/or
    box [x0, y0, x1, y1] in image pixels."""
    report(0.2, "segmenting")
    return objects.cut_out(
        project_id, str(params["reference_id"]), lambda: models.get("sam2", object_segment.load_model),
        point=params.get("point"), box=params.get("box"),
    )  # fmt: skip


@stage("read_reference")
def read_reference(project_id: str, params: dict[str, Any]) -> dict[str, Any]:
    """The local VLM reads a cutout: category, style, materials, colours, printed dims."""
    report(0.2, "reading")
    return objects.read(project_id, str(params["draft_id"])).model_dump()


@stage("make_object", heavy=True)
def make_object(project_id: str, params: dict[str, Any]) -> dict[str, Any]:
    """Retrieve (SigLIP 2) or generate (TRELLIS.2) the draft's object, normalize it, draw its
    symbol and register it. Params: draft_id, mode, dims_cm, region_m, category, turn, seed."""
    report(0.1, "matching the catalogue")
    return objects.make(
        project_id, str(params["draft_id"]), params,
        lambda: models.get("siglip2", object_retrieval.load_model), models.unload,
    )  # fmt: skip


@stage("import_object")
def import_object(project_id: str, params: dict[str, Any]) -> dict[str, Any]:
    """Normalize an uploaded model (inputs/models/<file>) into the catalogue. Params: file,
    category, dims_cm, up, turn, licence, keep_size."""
    name = Path(
        str(params["file"])
    ).name  # no path tricks: only files in inputs/models/
    path = project_dir(project_id) / "inputs" / "models" / name
    if not path.is_file():
        raise FileNotFoundError(f"no uploaded model {name}")
    report(0.3, "normalizing")
    return objects.import_model(path, str(params["category"]), params)


@stage("reorient_object")
def reorient_object(project_id: str, params: dict[str, Any]) -> dict[str, Any]:
    """Turn a local catalogue object by quarter turns (the front flip control)."""
    return objects.reorient(str(params["asset_id"]), int(params.get("turn", 2)))


@stage("bake_textures")
def bake_textures(project_id: str, params: dict[str, Any]) -> dict[str, Any]:
    """A variant's approved renders -> baked textures on the wall faces, floors and built-in
    fronts they see (render/bake.py), one set_material op per surface. Params: variant_id;
    outputs ["<render_id>/<output_id>", ...] (default: the approved ones); surfaces (default:
    every one the renders see)."""
    report(0.1, "baking")
    outputs, surfaces = params.get("outputs"), params.get("surfaces")
    return bake.bake_variant(
        project_id,
        str(params["variant_id"]),
        [str(x) for x in outputs] if outputs is not None else None,
        [str(x) for x in surfaces] if surfaces is not None else None,
    )


@stage("render_concept", heavy=True)
def render_concept(project_id: str, params: dict[str, Any]) -> dict[str, Any]:
    """renders/<render_id>/ passes -> outputs/<n>.png and .json with a local diffusion backend
    (see render/diffusion.py for the params). Never edits the scene."""
    root = project_dir(project_id)
    passes = load_passes(root, str(params["render_id"]))
    report(0.05, "loading the diffusion model")
    r = diffusion.resolve_for(project_id, passes.variant_id)
    return diffusion.generate(root, r, params).model_dump(mode="json")
