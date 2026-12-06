"""HTTP API: projects, uploads, stage jobs on the RQ "gpu" queue, scene, artifacts."""

import json
import os
import shutil
import uuid
from pathlib import Path
from typing import Annotated, Any

from fastapi import Body, Depends, FastAPI, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from redis import Redis
from rq import Queue
from rq.exceptions import NoSuchJobError
from rq.job import Job, JobStatus

from scaenographia import scene_store
from scaenographia.placement.client import LLMError, plan_edits
from scaenographia.placement.solver import PlacementError, apply_calls, load_catalog
from scaenographia.scene.legacy import Project, Scene
from scaenographia.storage import SUBDIRS, project_dir
from scaenographia.worker.stages import STAGES
from scaenographia.worker.tasks import run_stage

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi"}
CHUNK = 8 * 2**20
JOB_TIMEOUT = 12 * 3600  # long videos through reconstruction can take hours
KEEP_JOBS = (
    7 * 24 * 3600
)  # RQ's default 500 s would make finished jobs vanish from /jobs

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
    (root / "project.json").write_text(project.model_dump_json(exclude={"scene"}))
    return project


@app.post("/projects/{project_id}/floorplan", status_code=201)
def upload_floorplan(root: ProjectDir, file: UploadFile) -> dict[str, Any]:
    dest = _replace_input(root, "floorplan", file.filename, IMAGE_EXTS)
    with dest.open("wb") as out:
        shutil.copyfileobj(file.file, out, CHUNK)
    return {"path": str(dest.relative_to(root)), "bytes": dest.stat().st_size}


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


@app.api_route(
    "/projects/{project_id}/artifacts/{path:path}", methods=["GET", "HEAD"]
)  # HEAD: "is it there?"
def get_artifact(root: ProjectDir, path: str) -> FileResponse:
    target = (root / path).resolve()
    if not target.is_relative_to(root.resolve()) or not target.is_file():
        raise HTTPException(404, "artifact not found")
    return FileResponse(target)
