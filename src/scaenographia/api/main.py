"""HTTP API: projects, uploads, base scenes and variants (op log, undo/redo, resolve, diff),
stage jobs on the RQ "gpu" queue with progress over server-sent events, artifacts.

The legacy scene endpoints (/scene, /scene/versions, /prompt) still serve the current web
editor. TODO: retire them once the editor works on variants."""

import json
import os
import shutil
import time
import uuid
from collections.abc import Iterator
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Annotated, Any

import numpy as np
from fastapi import (
    Body,
    Depends,
    FastAPI,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from redis import Redis
from rq import Queue
from rq.exceptions import NoSuchJobError
from rq.job import Job, JobStatus
from rq.registry import StartedJobRegistry

from scaenographia import scene_store, variant_store
from scaenographia.design.ops import Op, OpError
from scaenographia.design.tidy import Tidied, tidy
from scaenographia.design.variants import (
    SavedView,
    SceneDiff,
    Variant,
    as_built,
    diff,
    replay,
    resolve,
)
from scaenographia.export.gltf import to_glb
from scaenographia.export.review import review_bundle
from scaenographia.geometry import meshes
from scaenographia.ichnographia.dxf import scene_to_dxf
from scaenographia.ichnographia.space_plan import Paper, space_plan_svgs, to_pdf
from scaenographia.objects.catalog import CatalogItem, load_catalog
from scaenographia.objects.normalize import MODEL_EXTS
from scaenographia.placement.client import LLMError, plan_edits
from scaenographia.placement.solver import PlacementError, apply_calls
from scaenographia.prompting.region import SpatialPrompt
from scaenographia.prompting.resolvers import RegionPlan, plan_prompt
from scaenographia.reconstruction import calibrate as calibration
from scaenographia.reconstruction.spatiallm_layout import read_ply
from scaenographia.render.backends import BACKENDS, available
from scaenographia.render.passes import (
    PassError,
    RenderCamera,
    RenderEntry,
    RenderOutput,
    RenderPasses,
    delete_output,
    delete_render,
    list_renders,
    load_outputs,
    save_passes,
)
from scaenographia.scene.legacy import Project, Scene, to_design
from scaenographia.scene.models import Material, Style, StyleSpec
from scaenographia.scene.models import Scene as DesignScene
from scaenographia.scene.resolved import ResolvedScene
from scaenographia.storage import PROJECT_ID, SUBDIRS, data_root, project_dir
from scaenographia.styling.daylight import Daylight, daylight
from scaenographia.styling.library import load_materials, load_styles, materials_for
from scaenographia.styling.mapper import MappedStyle, map_spec
from scaenographia.styling.spec import describe_style
from scaenographia.worker.stages import STAGES
from scaenographia.worker.tasks import run_stage

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi"}
CHUNK = 8 * 2**20
REFERENCE_POINTS = (
    300_000  # in the glTF: enough to check walls against, small enough to open
)
JOB_TIMEOUT = 12 * 3600  # long videos through reconstruction can take hours
KEEP_JOBS = (
    7 * 24 * 3600
)  # RQ's default 500 s would make finished jobs vanish from /jobs
FINAL_STATUSES = {"finished", "failed", "stopped", "canceled", "blocked"}
EVENT_POLL = 0.5  # seconds between job status reads for /jobs/{id}/events
EVENT_KEEPALIVE = (
    15.0  # seconds; an idle stream sends a comment so proxies keep it open
)

app = FastAPI(title="scaenographia")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],  # Vite dev server
    allow_methods=["*"],
    allow_headers=["*"],
)
# Catalogue GLBs (assets/models/...), referenced by SceneObject.asset as "assets/...".
ASSETS = Path(__file__).resolve().parents[3] / "assets"
app.mount("/assets", StaticFiles(directory=ASSETS, check_dir=False), name="assets")


def get_redis() -> Redis:
    return Redis.from_url(os.environ.get("REDIS_URL", "redis://localhost:6379/0"))


RedisDep = Annotated[Redis, Depends(get_redis)]


def existing_project(project_id: str) -> Path:
    try:
        root = project_dir(project_id)
    except ValueError:
        raise HTTPException(404, "project not found") from None
    if not (root / "project.json").is_file():
        raise HTTPException(404, "project not found")
    return root


ProjectDir = Annotated[Path, Depends(existing_project)]


def _replace_input(
    root: Path, stem: str, filename: str | None, allowed: set[str]
) -> Path:
    """inputs/<stem><ext> for an upload, after removing any earlier upload of that stem."""
    ext = Path(filename or "").suffix.lower()
    if ext not in allowed:
        raise HTTPException(
            415,
            f"unsupported file type {ext or '(none)'}; use one of {sorted(allowed)}",
        )
    for old in (root / "inputs").glob(f"{stem}.*"):
        old.unlink()
    return root / "inputs" / f"{stem}{ext}"


class CreateProject(BaseModel):
    name: str


@app.post("/projects", status_code=201)
def create_project(body: CreateProject) -> Project:
    project = Project(id=uuid.uuid4().hex, name=body.name)
    root = project_dir(project.id)
    for sub in SUBDIRS:
        (root / sub).mkdir(parents=True)
    info = ProjectInfo(id=project.id, name=project.name, created=datetime.now(UTC))
    (root / "project.json").write_text(info.model_dump_json(exclude={"floorplan"}))
    return project


class ProjectInfo(BaseModel):
    id: str
    name: str
    created: datetime | None = None
    floorplan: str | None = Field(
        default=None, description="Artifact path of the uploaded plan image"
    )


class RenameBody(BaseModel):
    name: str = Field(min_length=1, max_length=200)


def _info(root: Path) -> ProjectInfo:
    info = ProjectInfo.model_validate_json((root / "project.json").read_text())
    if info.created is None:
        # shortcut: projects made before `created` was stored use their oldest subfolder's
        # mtime, which moves if files are added to every subfolder; fine for old projects.
        times = [(root / s).stat().st_mtime for s in SUBDIRS if (root / s).is_dir()]
        if times:
            info.created = datetime.fromtimestamp(min(times), UTC)
    plans = sorted((root / "inputs").glob("floorplan.*"))
    info.floorplan = str(plans[0].relative_to(root)) if plans else None
    return info


@app.get("/projects")
def list_projects() -> list[ProjectInfo]:
    """Every project, most recently changed first."""
    root = data_root()
    found = [
        p for p in (root.iterdir() if root.is_dir() else [])
        if PROJECT_ID.fullmatch(p.name) and (p / "project.json").is_file()
    ]  # fmt: skip
    found.sort(key=lambda p: (p / "project.json").stat().st_mtime, reverse=True)
    return [_info(p) for p in found]


@app.get("/projects/{project_id}")
def get_project(root: ProjectDir) -> ProjectInfo:
    return _info(root)


@app.patch("/projects/{project_id}")
def rename_project(root: ProjectDir, body: RenameBody) -> ProjectInfo:
    info = _info(root).model_copy(update={"name": body.name})
    (root / "project.json").write_text(info.model_dump_json(exclude={"floorplan"}))
    return info


@app.delete("/projects/{project_id}", status_code=204)
def delete_project(root: ProjectDir) -> None:
    """Delete the project: its files, scene history and settings. Cannot be undone."""
    scene_store.delete_project(root.name)
    shutil.rmtree(root)


@app.post("/projects/{project_id}/floorplan", status_code=201)
def upload_floorplan(root: ProjectDir, file: UploadFile) -> dict[str, Any]:
    dest = _replace_input(root, "floorplan", file.filename, IMAGE_EXTS)
    with dest.open("wb") as out:
        shutil.copyfileobj(file.file, out, CHUNK)
    return {"path": str(dest.relative_to(root)), "bytes": dest.stat().st_size}


@app.post("/projects/{project_id}/references", status_code=201)
def upload_reference(root: ProjectDir, file: UploadFile) -> dict[str, Any]:
    """A reference image ("a reading corner like this photo"); each upload is kept."""
    ext = Path(file.filename or "").suffix.lower()
    if ext not in IMAGE_EXTS:
        raise HTTPException(
            415,
            f"unsupported file type {ext or '(none)'}; use one of {sorted(IMAGE_EXTS)}",
        )
    ref_id = uuid.uuid4().hex
    dest = root / "inputs" / "references" / f"{ref_id}{ext}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("wb") as out:
        shutil.copyfileobj(file.file, out, CHUNK)
    return {
        "id": ref_id,
        "path": str(dest.relative_to(root)),
        "bytes": dest.stat().st_size,
    }


@app.post("/projects/{project_id}/models", status_code=201)
def upload_model(root: ProjectDir, file: UploadFile) -> dict[str, Any]:
    """A bought or downloaded 3D model for the import_object stage. A .gltf must be
    self-contained (embedded buffers and textures); prefer .glb."""
    ext = Path(file.filename or "").suffix.lower()
    if ext not in MODEL_EXTS:
        raise HTTPException(
            415,
            f"unsupported model type {ext or '(none)'}; use one of {sorted(MODEL_EXTS)}",
        )
    name = f"{uuid.uuid4().hex[:12]}{ext}"
    dest = root / "inputs" / "models" / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("wb") as out:
        shutil.copyfileobj(file.file, out, CHUNK)
    return {"file": name, "bytes": dest.stat().st_size}


@app.get("/catalog")
def get_catalog() -> dict[str, CatalogItem]:
    """The furniture catalogue: curated entries plus this machine's (fetched, retrieved,
    generated, imported). Files are under /assets/."""
    return load_catalog()


@app.get("/materials")
def get_materials() -> dict[str, Material]:
    """The material library: curated plain colours plus fetched PBR materials (/assets/...)."""
    return load_materials()


@app.get("/styles")
def get_styles() -> dict[str, Style]:
    return load_styles()


class MapRequest(BaseModel):
    spec: StyleSpec
    # The scene's own materials join the library, so a mapped colour is not made twice.
    project_id: str | None = None
    variant_id: str | None = None


@app.post("/styles/map")
def map_style(body: MapRequest) -> MappedStyle:
    """StyleSpec -> materials, deterministically (tag match + CIEDE2000); new exact colours
    are returned for the caller to add with the style (add_material, set_style ops)."""
    library = load_materials()
    if body.project_id and body.variant_id:
        root = existing_project(body.project_id)
        library = materials_for(_resolve(root, _variant(root, body.variant_id)).scene)
    return map_spec(body.spec, library)


@app.get("/projects/{project_id}/references")
def list_references(root: ProjectDir) -> list[dict[str, str]]:
    folder = root / "inputs" / "references"
    paths = sorted(folder.iterdir()) if folder.is_dir() else []
    return [{"id": p.stem, "path": str(p.relative_to(root))} for p in paths]


@app.delete("/projects/{project_id}/references/{reference_id}", status_code=204)
def delete_reference(root: ProjectDir, reference_id: str) -> None:
    """Delete an uploaded reference image. Objects already made from it keep their copy."""
    _reference_images(root, [reference_id])[0].unlink()


@app.post("/projects/{project_id}/video", status_code=201)
async def upload_video(
    root: ProjectDir, request: Request, filename: Annotated[str, Query()]
) -> dict[str, Any]:
    """Raw request body streamed straight to disk (no multipart, no temp copy), so
    multi-GB videos never sit in memory: POST the file bytes with ?filename=walk.mp4."""
    dest = _replace_input(root, "video", filename, VIDEO_EXTS)
    part = dest.with_suffix(dest.suffix + ".part")
    try:
        with part.open("wb") as out:
            async for chunk in request.stream():
                out.write(chunk)
        if part.stat().st_size == 0:
            raise HTTPException(400, "empty upload")
        part.rename(dest)  # only a complete upload becomes visible to stages
    finally:
        part.unlink(missing_ok=True)
    return {"path": str(dest.relative_to(root)), "bytes": dest.stat().st_size}


@app.post("/projects/{project_id}/jobs/{stage}", status_code=202)
def enqueue_stage(
    root: ProjectDir,
    stage: str,
    redis: RedisDep,
    params: Annotated[dict[str, Any] | None, Body()] = None,
    after: Annotated[str | None, Query()] = None,
) -> dict[str, str]:
    """Queue a stage; with ?after=<job id> it waits for that job and is blocked if it fails."""
    if stage not in STAGES:
        raise HTTPException(404, f"unknown stage {stage!r}; known: {sorted(STAGES)}")
    job = Queue("gpu", connection=redis).enqueue_call(
        run_stage,
        args=(stage, root.name, params or {}),
        timeout=JOB_TIMEOUT,
        result_ttl=KEEP_JOBS,
        failure_ttl=KEEP_JOBS,
        meta={"stage": stage, "project_id": root.name, "progress": 0.0},
        depends_on=after,
    )
    return {"job_id": job.id}


@app.get("/jobs/{job_id}")
def job_status(job_id: str, redis: RedisDep) -> dict[str, Any]:
    try:
        job = Job.fetch(job_id, connection=redis)
    except NoSuchJobError:
        raise HTTPException(404, "job not found") from None
    status = job.get_status()
    status = status.value if status else None
    # RQ leaves a job deferred forever when what it waits on fails; report that as final.
    if status == "deferred" and any(
        d is None
        or d.get_status() in (JobStatus.FAILED, JobStatus.STOPPED, JobStatus.CANCELED)
        for d in job.fetch_dependencies()
    ):
        status = "blocked"
    latest = job.latest_result()
    return {
        "id": job.id,
        "stage": job.meta.get("stage"),
        "project_id": job.meta.get("project_id"),
        "status": status,
        "progress": job.meta.get("progress"),
        "message": job.meta.get("message"),
        "peak_vram_mb": job.meta.get("peak_vram_mb"),
        "result": job.return_value(),
        "error": latest.exc_string if latest and latest.exc_string else None,
    }


@app.get("/jobs/{job_id}/events")
def job_events(job_id: str, redis: RedisDep) -> StreamingResponse:
    """Server-sent events: the job's status (as GET /jobs/{id}) each time it changes, until
    it is final."""
    job_status(job_id, redis)  # 404 before the stream starts

    def stream() -> Iterator[str]:
        last, quiet = None, 0.0
        while True:
            status = job_status(job_id, redis)
            if status != last:
                yield f"data: {json.dumps(status, default=str)}\n\n"
                last, quiet = status, 0.0
            elif quiet >= EVENT_KEEPALIVE:
                yield ": keep-alive\n\n"
                quiet = 0.0
            if status["status"] in FINAL_STATUSES:
                return
            time.sleep(EVENT_POLL)
            quiet += EVENT_POLL

    return StreamingResponse(
        stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"}
    )


@app.get("/projects/{project_id}/scene")
def get_scene(root: ProjectDir) -> Scene:
    return scene_store.load_scene(root.name)


@app.put("/projects/{project_id}/scene")
def put_scene(root: ProjectDir, scene: Scene) -> Scene:
    scene_store.save_scene(root.name, scene, "editor")
    return scene


class ProjectMeta(BaseModel):
    """Editor settings kept per project. Names match the web app's (camelCase)."""

    model_config = ConfigDict(extra="forbid")
    floorplan: str | None = None  # artifact path, e.g. inputs/floorplan.png
    video: str | None = None
    metresPerPx: float | None = Field(
        None, gt=0
    )  # plan image scale from the reference line
    mirrored: bool | None = None  # the home is the plan's mirror image
    jobs: list[str] | None = None  # this project's job ids, newest first
    # Plan image underlay in the design editor: opacity, rotation about its top-left corner
    # (degrees), and where that corner sits on the plan (metres).
    underlayOpacity: float | None = Field(None, ge=0, le=1)
    underlayRotation: float | None = None
    underlayOffset: tuple[float, float] | None = None
    # Manual dimension lines drawn in the design editor: [[x, y], [x, y]] in metres.
    dimensions: list[tuple[tuple[float, float], tuple[float, float]]] | None = None


@app.get("/projects/{project_id}/meta")
def get_meta(root: ProjectDir) -> dict[str, Any]:
    project = json.loads((root / "project.json").read_text())
    return {"name": project["name"]} | scene_store.load_meta(root.name)


@app.patch("/projects/{project_id}/meta")
def patch_meta(root: ProjectDir, patch: ProjectMeta) -> dict[str, Any]:
    """Merge the given settings (fields left out stay as they are)."""
    scene_store.update_meta(root.name, patch.model_dump(exclude_unset=True))
    return get_meta(root)


@app.get("/projects/{project_id}/scene/versions")
def scene_history(root: ProjectDir) -> list[dict[str, Any]]:
    """Every saved version (editor saves, prompts, pipeline stages), oldest first."""
    return scene_store.history(root.name)


@app.post("/projects/{project_id}/scene/versions/{version}/restore")
def restore_scene_version(root: ProjectDir, version: int) -> Scene:
    """Make an earlier version the latest again, as a new version (history is never rewritten)."""
    scene = scene_store.scene_at(root.name, version)
    if scene is None:
        raise HTTPException(404, "no such scene version")
    scene_store.save_scene(root.name, scene, "restore", f"version {version}")
    return scene


@app.get("/projects/{project_id}/scene/versions/{version}")
def scene_version(root: ProjectDir, version: int) -> Scene:
    scene = scene_store.scene_at(root.name, version)
    if scene is None:
        raise HTTPException(404, "no such scene version")
    return scene


class PromptRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=2000)
    # The editor's current (possibly unsaved) scene; defaults to the saved one.
    scene: Scene | None = None


class PromptResult(BaseModel):
    scene: Scene
    applied: list[str]


@app.post("/projects/{project_id}/prompt")
def prompt_scene(root: ProjectDir, body: PromptRequest) -> PromptResult:
    """Prompt -> local LLM tool calls -> deterministic solver -> saved scene. All or nothing."""
    scene = body.scene or get_scene(root)
    catalog = load_catalog()
    try:
        calls = plan_edits(body.prompt, scene, catalog)
    except LLMError as e:
        raise HTTPException(503, str(e)) from None
    try:
        scene, applied = apply_calls(scene, calls, catalog)
    except PlacementError as e:
        raise HTTPException(422, str(e)) from None
    scene_store.save_scene(root.name, scene, "prompt", body.prompt)
    return PromptResult(scene=scene, applied=applied)


@app.post("/projects/{project_id}/bases", status_code=201)
def create_base(root: ProjectDir, scene: DesignScene) -> dict[str, int]:
    """Store an as-built scene; variants are op logs over one of these."""
    return {"version": variant_store.save_base(root.name, scene)}


@app.post("/projects/{project_id}/bases/from-scene", status_code=201)
def import_base(root: ProjectDir) -> dict[str, int]:
    """A base scene from the project's latest legacy scene (vectorized and corrected plan)."""
    scene = to_design(scene_store.load_scene(root.name))
    return {"version": variant_store.save_base(root.name, scene)}


@app.get("/projects/{project_id}/bases")
def list_bases(root: ProjectDir) -> list[int]:
    return variant_store.base_versions(root.name)


@app.get("/projects/{project_id}/bases/{version}")
def get_base(root: ProjectDir, version: int) -> DesignScene:
    try:
        return variant_store.load_base(root.name, version)
    except KeyError as e:
        raise HTTPException(404, str(e)) from None


class NewVariant(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    base_version: int | None = None  # default: the latest base


class DuplicateVariant(BaseModel):
    name: str | None = Field(None, min_length=1, max_length=200)


def _variant(root: Path, variant_id: str) -> Variant:
    try:
        return variant_store.get(root.name, variant_id)
    except KeyError as e:
        raise HTTPException(404, str(e)) from None


def _resolve(root: Path, v: Variant, extra: list[Op] | None = None) -> ResolvedScene:
    base = variant_store.load_base(root.name, v.base_version)
    try:
        return resolve(base, [*v.ops, *(extra or [])])
    except OpError as e:
        raise HTTPException(422, str(e)) from None


@app.post("/projects/{project_id}/variants", status_code=201)
def create_variant(root: ProjectDir, body: NewVariant) -> Variant:
    versions = variant_store.base_versions(root.name)
    version = (
        body.base_version
        if body.base_version is not None
        else max(versions, default=None)
    )
    if version is None or version not in versions:
        raise HTTPException(409, "no such base scene; POST /projects/{id}/bases first")
    return variant_store.create(root.name, body.name, version)


@app.get("/projects/{project_id}/variants")
def list_variants(root: ProjectDir) -> list[Variant]:
    return variant_store.list_variants(root.name)


@app.get("/projects/{project_id}/variants/diff")
def diff_variants(
    root: ProjectDir, a: Annotated[str, Query()], b: Annotated[str, Query()]
) -> SceneDiff:
    """What variant b changes relative to variant a (added, removed, changed ids)."""
    scenes = []
    for vid in (a, b):
        v = _variant(root, vid)
        base = variant_store.load_base(root.name, v.base_version)
        scenes.append(replay(base, v.ops))
    return diff(*scenes)


@app.get("/projects/{project_id}/variants/{variant_id}")
def get_variant(root: ProjectDir, variant_id: str) -> Variant:
    return _variant(root, variant_id)


@app.post("/projects/{project_id}/variants/{variant_id}/duplicate", status_code=201)
def duplicate_variant(
    root: ProjectDir, variant_id: str, body: DuplicateVariant
) -> Variant:
    v = _variant(root, variant_id)
    return variant_store.create(
        root.name, body.name or f"{v.name} (copy)", v.base_version, v.ops, v.views
    )


@app.patch("/projects/{project_id}/variants/{variant_id}")
def rename_variant(root: ProjectDir, variant_id: str, body: RenameBody) -> Variant:
    _variant(root, variant_id)
    return variant_store.rename(root.name, variant_id, body.name)


@app.put("/projects/{project_id}/variants/{variant_id}/views")
def set_views(
    root: ProjectDir, variant_id: str, views: Annotated[list[SavedView], Body()]
) -> Variant:
    """Replace the variant's saved views (named cameras of the 3D view)."""
    _variant(root, variant_id)
    names = [v.name for v in views]
    if len(set(names)) != len(names):
        raise HTTPException(422, "view names must be unique")
    return variant_store.set_views(root.name, variant_id, views)


@app.get("/projects/{project_id}/variants/{variant_id}/walls/{key}.glb")
def wall_glb(root: ProjectDir, variant_id: str, key: str) -> Response:
    """One wall's mesh as GLB, by the key the resolved scene gives it. The key is a hash of
    the wall's inputs, so the response never changes: browsers keep it."""
    mesh = meshes.cached(key)
    if mesh is None:  # evicted, or the server restarted: rebuild it from the variant
        found = [
            m for m in _resolve(root, _variant(root, variant_id)).meshes if m.key == key
        ]
        if not found:
            raise HTTPException(404, "no such wall mesh in this variant")
        mesh = found[0]
    return Response(
        meshes.to_glb(mesh), media_type="model/gltf-binary",
        headers={"Cache-Control": "public, max-age=31536000, immutable"},
    )  # fmt: skip


@app.delete("/projects/{project_id}/variants/{variant_id}", status_code=204)
def delete_variant(root: ProjectDir, variant_id: str) -> None:
    _variant(root, variant_id)
    variant_store.delete(root.name, variant_id)


@app.post("/projects/{project_id}/variants/{variant_id}/ops")
def apply_ops(
    root: ProjectDir, variant_id: str, ops: Annotated[list[Op], Body(min_length=1)]
) -> ResolvedScene:
    """Append ops (all or nothing) and return the resolved scene with its warnings."""
    v = _variant(root, variant_id)
    resolved = _resolve(
        root, v, ops
    )  # an invalid op raises here, before anything is saved
    variant_store.push(root.name, variant_id, ops)
    return resolved


@app.post("/projects/{project_id}/variants/{variant_id}/ops/preview")
def preview_ops(
    root: ProjectDir, variant_id: str, ops: Annotated[list[Op], Body(min_length=1)]
) -> ResolvedScene:
    """Resolve as if the ops were appended, without saving: for ghost previews."""
    return _resolve(root, _variant(root, variant_id), ops)


@app.post("/projects/{project_id}/variants/{variant_id}/tidy-walls")
def tidy_walls(root: ProjectDir, variant_id: str) -> Tidied:
    """The tidy_walls op that closes the drafted walls' small gaps (not applied: post it to
    /ops), and the wall ends it left open."""
    v = _variant(root, variant_id)
    return tidy(replay(variant_store.load_base(root.name, v.base_version), v.ops))


@app.post("/projects/{project_id}/variants/{variant_id}/undo")
def undo_op(root: ProjectDir, variant_id: str) -> ResolvedScene:
    _variant(root, variant_id)
    v = variant_store.undo(root.name, variant_id)
    if v is None:
        raise HTTPException(409, "nothing to undo")
    return _resolve(root, v)


@app.post("/projects/{project_id}/variants/{variant_id}/redo")
def redo_op(root: ProjectDir, variant_id: str) -> ResolvedScene:
    _variant(root, variant_id)
    v = variant_store.redo(root.name, variant_id)
    if v is None:
        raise HTTPException(409, "nothing to redo")
    return _resolve(root, v)


def _reference_images(root: Path, ids: list[str]) -> list[Path]:
    images = []
    for ref in ids:
        if not PROJECT_ID.fullmatch(
            ref
        ):  # same uuid4-hex form; keeps the glob inside the folder
            raise HTTPException(422, f"bad reference id {ref!r}")
        found = sorted((root / "inputs" / "references").glob(f"{ref}.*"))
        if not found:
            raise HTTPException(404, f"no reference image {ref}")
        images.append(found[0])
    return images


class StyleRequest(BaseModel):
    reference_image_ids: list[str] = Field(min_length=1, max_length=8)
    text: str = Field("", max_length=2000)


@app.post("/projects/{project_id}/style-spec")
def style_spec(root: ProjectDir, body: StyleRequest) -> StyleSpec:
    """Reference photos (+ a brief) -> a StyleSpec, read by the local VLM. Map it with
    POST /styles/map to see which materials it gets; nothing is saved."""
    try:
        return describe_style(
            _reference_images(root, body.reference_image_ids), body.text
        )
    except LLMError as e:
        raise HTTPException(503, str(e)) from None


@app.post("/projects/{project_id}/region-prompt")
def region_prompt(root: ProjectDir, body: SpatialPrompt) -> RegionPlan:
    """Region + text + reference images -> candidate ops per tool call, for the editor to
    preview (POST .../ops/preview) and the user to accept (POST .../ops). Saves nothing."""
    resolved = _resolve(root, _variant(root, body.variant_id))
    images = _reference_images(root, body.reference_image_ids)
    try:
        return plan_prompt(body, resolved, load_catalog(), images)
    except LLMError as e:
        raise HTTPException(503, str(e)) from None
    except ValueError as e:  # no region and nothing selected
        raise HTTPException(422, str(e)) from None


@app.get("/projects/{project_id}/variants/{variant_id}/resolved")
def resolved_variant(root: ProjectDir, variant_id: str) -> ResolvedScene:
    return _resolve(root, _variant(root, variant_id))


@app.get("/projects/{project_id}/variants/{variant_id}/daylight")
def variant_daylight(
    root: ProjectDir,
    variant_id: str,
    day: Annotated[date | None, Query(alias="date")] = None,
) -> Daylight:
    """The sun over one day (default today) at the scene's site, as plan directions, and the
    presets' times. Without a site, a default one: set it with the set_site op."""
    scene = _resolve(root, _variant(root, variant_id)).scene
    return daylight(scene.site, day or date.today(), scene.north_deg)


@app.get("/projects/{project_id}/variants/{variant_id}/export.dxf")
def export_dxf(root: ProjectDir, variant_id: str) -> FileResponse:
    """The variant's ground plan as DXF in metres: as-built, proposed and demolished walls on
    their own layers, openings, rooms, furniture and dimensions. Kept in exports/."""
    v = _variant(root, variant_id)
    base = variant_store.load_base(root.name, v.base_version)
    out = root / "exports" / f"{v.id}.dxf"
    out.parent.mkdir(exist_ok=True)
    scene_to_dxf(_resolve(root, v), out, as_built(base, v.ops))
    return FileResponse(out, media_type="image/vnd.dxf", filename=f"{v.name}.dxf")


@app.get("/projects/{project_id}/variants/{variant_id}/export.glb")
def export_glb(
    root: ProjectDir, variant_id: str, reference_cloud: bool = False
) -> FileResponse:
    """The variant as one binary glTF for Blender and Unity: House > Room > {Walls, Floor,
    Ceiling, Objects, Lights}, PBR materials, a lightmap UV set, lights and the saved views as
    cameras (docs/unity.md, export/blender_setup.py). reference_cloud adds the calibration's
    registered point cloud (plan coordinates) as Reference > reference.points. Kept in exports/."""
    v = _variant(root, variant_id)
    cloud = None
    if reference_cloud:
        ply = root / calibration.CLOUD
        if not ply.is_file():
            raise HTTPException(
                404, "no registered point cloud: run calibrate on the video first"
            )
        xyz, rgb = read_ply(ply)
        keep = np.random.default_rng(0).permutation(len(xyz))[:REFERENCE_POINTS]
        cloud = xyz[keep], rgb[keep]
    out = root / "exports" / f"{v.id}{'-reference' if cloud else ''}.glb"
    out.parent.mkdir(exist_ok=True)
    out.write_bytes(to_glb(_resolve(root, v), v.views, cloud))
    return FileResponse(out, media_type="model/gltf-binary", filename=f"{v.name}.glb")


@app.get("/projects/{project_id}/variants/{variant_id}/review.zip")
def export_review(root: ProjectDir, variant_id: str) -> FileResponse:
    """A static review bundle for a client: index.html with the space-plan sheets (comments
    pinned), the variant's approved renders (all, if none is approved) and the comment list.
    Opens offline in any browser. Kept in exports/review-<variant_id>/ and its zip."""
    v = _variant(root, variant_id)
    project = json.loads((root / "project.json").read_text())["name"]
    outputs = [o for e in list_renders(root) for o in e.outputs if o.variant_id == v.id]
    try:
        zipped = review_bundle(_resolve(root, v), project, v.name, root, outputs,
                               root / "exports" / f"review-{v.id}")  # fmt: skip
    except ValueError as e:  # the plan does not fit the paper
        raise HTTPException(422, str(e)) from None
    return FileResponse(
        zipped,
        media_type="application/zip",
        filename=f"{project} - {v.name} review.zip",
    )


def _space_plan(
    root: Path, variant_id: str, paper: Paper, scale: int | None
) -> list[str]:
    v = _variant(root, variant_id)
    project = json.loads((root / "project.json").read_text())["name"]
    try:
        return space_plan_svgs(
            _resolve(root, v),
            project,
            v.name,
            paper=paper,
            scale=scale,
            revision=str(len(v.ops)),
        )
    except ValueError as e:  # the plan does not fit the paper at that scale
        raise HTTPException(422, str(e)) from None


@app.get("/projects/{project_id}/variants/{variant_id}/space-plan.pdf")
def export_space_plan_pdf(
    root: ProjectDir, variant_id: str, paper: Paper = "A3", scale: int | None = None
) -> FileResponse:
    """The variant's space plan: furniture, finishes and lighting plans, room schedule and
    any warnings, one sheet per page. scale: 50 or 100; omitted, 1:50 if the plan fits.
    Kept in exports/."""
    v = _variant(root, variant_id)
    out = root / "exports" / f"{v.id}-space-plan.pdf"
    out.parent.mkdir(exist_ok=True)
    out.write_bytes(to_pdf(_space_plan(root, variant_id, paper, scale)))
    return FileResponse(
        out, media_type="application/pdf", filename=f"{v.name} space plan.pdf"
    )


@app.get("/projects/{project_id}/variants/{variant_id}/space-plan/{sheet}.svg")
def export_space_plan_svg(
    root: ProjectDir,
    variant_id: str,
    sheet: int,
    paper: Paper = "A3",
    scale: int | None = None,
) -> Response:
    """One sheet of the space plan as SVG, numbered from 1 as in its title block."""
    svgs = _space_plan(root, variant_id, paper, scale)
    if not 1 <= sheet <= len(svgs):
        raise HTTPException(404, f"sheet {sheet} not in 1..{len(svgs)}")
    return Response(svgs[sheet - 1], media_type="image/svg+xml")


class RenderUpload(BaseModel):
    """What comes with the passes: the variant, the camera and the object-ID legend."""

    model_config = ConfigDict(extra="forbid")
    variant_id: str
    view: str | None = None
    camera: RenderCamera
    legend: dict[int, str] = Field(description="Object id in ids.png -> surface key.")


@app.post("/projects/{project_id}/renders", status_code=201)
async def upload_render(
    root: ProjectDir,
    meta: Annotated[str, Form(description="RenderUpload as JSON.")],
    beauty: UploadFile,
    normals: UploadFile,
    ids: Annotated[
        UploadFile,
        Form(
            description="Surface id per pixel (legend key, 0 = nothing), uint16 little-endian, row-major, top row first."
        ),
    ],
    depth: Annotated[
        UploadFile,
        Form(
            description="Linear view depth, float32, row-major, top row first; 0 for background."
        ),
    ],
) -> RenderPasses:
    """Control passes from the 3D view -> renders/<render_id>/ (see render/passes.py). Generate
    images from them with the render_concept stage."""
    try:
        up = RenderUpload.model_validate_json(meta)
    except ValueError as e:
        raise HTTPException(422, f"meta: {e}") from None
    r = _resolve(root, _variant(root, up.variant_id))
    try:
        return save_passes(
            root, uuid.uuid4().hex, up.variant_id, r, up.camera, up.legend, up.view,
            await beauty.read(), await normals.read(), await ids.read(), await depth.read(),
        )  # fmt: skip
    except PassError as e:
        raise HTTPException(422, str(e)) from None


@app.get("/projects/{project_id}/renders")
def renders(root: ProjectDir) -> list[RenderEntry]:
    """Every render's passes and generated images, oldest first."""
    return list_renders(root)


class RenderJob(BaseModel):
    id: str
    render_id: str
    status: str | None
    progress: float | None
    message: str | None


@app.get("/projects/{project_id}/render-jobs")
def render_jobs(root: ProjectDir, redis: RedisDep) -> list[RenderJob]:
    """This project's concept renders waiting or running, running first."""
    q = Queue("gpu", connection=redis)
    ids = [*StartedJobRegistry(queue=q).get_job_ids(), *q.get_job_ids()]
    out: list[RenderJob] = []
    for job in Job.fetch_many(ids, connection=redis):
        if job is None or job.meta.get("project_id") != root.name:
            continue
        if job.meta.get("stage") != "render_concept":
            continue
        status = job.get_status()
        out.append(
            RenderJob(
                id=job.id,
                render_id=str(job.args[2].get("render_id", "")),
                status=status.value if status else None,
                progress=job.meta.get("progress"),
                message=job.meta.get("message"),
            )
        )
    return out


@app.delete("/projects/{project_id}/renders/{render_id}", status_code=204)
def remove_render(root: ProjectDir, render_id: str) -> None:
    """Delete a view and every image made from it."""
    try:
        delete_render(root, render_id)
    except KeyError as e:
        raise HTTPException(404, str(e)) from None


@app.delete(
    "/projects/{project_id}/renders/{render_id}/outputs/{output_id}", status_code=204
)
def remove_render_output(root: ProjectDir, render_id: str, output_id: str) -> None:
    """Delete one image; its view goes too once it has no image left."""
    try:
        delete_output(root, render_id, output_id)
    except KeyError as e:
        raise HTTPException(404, str(e)) from None


class Approval(BaseModel):
    approved: bool


@app.put("/projects/{project_id}/renders/{render_id}/outputs/{output_id}/approved")
def approve_render(
    root: ProjectDir, render_id: str, output_id: str, body: Approval
) -> RenderOutput:
    """Mark an image approved: the room's first approved image is its style lock."""
    try:
        outputs = load_outputs(root, render_id)
    except KeyError as e:
        raise HTTPException(404, str(e)) from None
    out = next((o for o in outputs if o.id == output_id), None)
    if out is None:
        raise HTTPException(404, "render not found")
    out.approved = body.approved
    path = root / "renders" / render_id / "outputs" / f"{output_id}.json"
    path.write_text(out.model_dump_json(indent=1))
    return out


class BackendInfo(BaseModel):
    name: str
    models: list[str]
    licence: str
    defaults: dict[str, float | str]
    available: bool = Field(
        description="Its weights are downloaded (renders never download)."
    )


@app.get("/render/backends")
def render_backends() -> list[BackendInfo]:
    return [
        BackendInfo(
            name=n,
            models=list(m),
            licence=lic,
            defaults=d,
            available=available(n),
        )
        for n, (m, lic, d) in BACKENDS.items()
    ]


@app.post("/projects/{project_id}/roomplan", status_code=201)
def upload_roomplan(root: ProjectDir, file: UploadFile) -> dict[str, Any]:
    """An Apple RoomPlan scan (USDZ), for the calibrate stage with source "roomplan"."""
    dest = _replace_input(
        root, "roomplan", file.filename, {".usdz", ".usd", ".usdc", ".usda"}
    )
    with dest.open("wb") as out:
        shutil.copyfileobj(file.file, out, CHUNK)
    return {"path": str(dest.relative_to(root)), "bytes": dest.stat().st_size}


@app.get("/projects/{project_id}/calibration")
def get_calibration(root: ProjectDir) -> calibration.Calibration:
    """The last calibrate run: the fit, the measurements and the camera path on the plan."""
    try:
        return calibration.load(root.name)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e)) from None


class AcceptBody(BaseModel):
    ids: list[str] = Field(min_length=1, description="Measurement ids to accept.")


@app.post("/projects/{project_id}/calibration/accept", status_code=201)
def accept_calibration(root: ProjectDir, body: AcceptBody) -> calibration.Accepted:
    """Apply the chosen measurements as a new as-built base and rebase the variants onto it."""
    try:
        return calibration.accept(root.name, body.ids)
    except calibration.StaleCalibration as e:
        raise HTTPException(409, str(e)) from None
    except (OpError, ValueError) as e:
        raise HTTPException(422, str(e)) from None
    except FileNotFoundError as e:
        raise HTTPException(404, str(e)) from None


@app.get("/projects/{project_id}/artifacts/{path:path}")
@app.head(  # "is it there?"; its own route so the two get distinct OpenAPI operation ids
    "/projects/{project_id}/artifacts/{path:path}", operation_id="head_artifact"
)
def get_artifact(root: ProjectDir, path: str) -> FileResponse:
    target = (root / path).resolve()
    if not target.is_relative_to(root.resolve()) or not target.is_file():
        raise HTTPException(404, "artifact not found")
    return FileResponse(target)
