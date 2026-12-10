"""A render job: the passes, a deterministic prompt and a backend -> one image and its metadata.

The backend runs as a subprocess in envs/render (its diffusers needs a transformers the main env
can't have): it loads, generates and unloads there, and exits. The worker runs this as a heavy
stage, so the vLLM server sleeps first and always wakes after (worker/models.py)."""

import hashlib
import json
import os
import subprocess
import tempfile
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from scaenographia import variant_store
from scaenographia.design.variants import resolve
from scaenographia.render.backends import BACKENDS, Job, strengths
from scaenographia.render.passes import RenderOutput, list_renders, load_passes
from scaenographia.render.prompting import LIGHTING, NEGATIVE, build_prompt, for_backend
from scaenographia.scene.resolved import ResolvedScene
from scaenographia.worker.progress import report as report_progress

ROOT = Path(__file__).resolve().parents[3]
ENV = ROOT / "envs/render"


class RenderError(RuntimeError):
    pass


def python() -> Path:
    return Path(os.environ.get("RENDER_PYTHON", ENV / ".venv/bin/python"))


def variant_seed(variant_id: str) -> int:
    """The same seed for every render of a variant, so options differ by design, not noise."""
    return int(hashlib.sha256(variant_id.encode()).hexdigest()[:8], 16)


def run_backend(job: Job, job_path: Path, timeout: int = 1800) -> dict[str, Any]:
    """Run envs/render/run.py on one job; returns its report (load/run seconds, peak VRAM)."""
    exe = python()
    if not exe.exists():
        raise RenderError(f"render env missing at {ENV}: run `uv sync` there")
    job_path.write_text(json.dumps(job, indent=1))
    lines: list[str] = []
    with tempfile.TemporaryFile("w+") as err:
        proc = subprocess.Popen(
            [str(exe), str(ENV / "run.py"), str(job_path)],
            stdout=subprocess.PIPE, stderr=err, text=True,
        )  # fmt: skip
        timer = threading.Timer(timeout, proc.kill)
        timer.start()
        try:
            assert proc.stdout is not None
            for line in proc.stdout:  # streamed, so each step shows as progress
                lines.append(line)
                if line.startswith("PROGRESS "):
                    step, steps = map(int, line.split()[1:3])
                    report_progress(
                        0.1 + 0.85 * step / steps, f"step {step} of {steps}"
                    )
            proc.wait()
        finally:
            timed_out = not timer.is_alive() and proc.returncode != 0
            timer.cancel()
        if timed_out:
            raise RenderError(f"{job['backend']} took longer than {timeout} s")
        if proc.returncode != 0:
            err.seek(0)
            tail = "\n".join(err.read().strip().splitlines()[-15:])
            raise RenderError(f"{job['backend']} failed:\n{tail}")
    stdout = "".join(lines)
    lines = [ln for ln in lines if ln.startswith("{")]
    if not lines or not Path(job["out"]).exists():
        raise RenderError(f"{job['backend']} wrote no image:\n{stdout[-2000:]}")
    return json.loads(lines[-1])


def style_lock(root: Path, variant_id: str, room_id: str | None) -> str | None:
    """The first approved render of this room in this variant (project path), if any."""
    approved = [
        o
        for e in list_renders(root)
        for o in e.outputs
        if o.approved and o.variant_id == variant_id and o.room_id == room_id
    ]
    return min(approved, key=lambda o: o.created).image if approved else None


def generate(root: Path, r: ResolvedScene, params: dict[str, Any]) -> RenderOutput:
    """Params: render_id, backend, lighting (morning|midday|golden_hour|evening), extra_text,
    strengths (backend defaults on top), seed (default: the variant's), reference (a project
    path) and style_lock (reuse the room's first approved render as the reference instead)."""
    render_id = str(params["render_id"])
    backend = str(params.get("backend", "qwen_edit"))
    if backend not in BACKENDS:
        raise ValueError(f"unknown backend {backend!r}; known: {sorted(BACKENDS)}")
    passes = load_passes(root, render_id)
    s = strengths(backend, dict(params.get("strengths") or {}))
    lighting = params.get("lighting")
    if lighting is not None and lighting not in LIGHTING:
        raise ValueError(f"unknown lighting {lighting!r}; known: {sorted(LIGHTING)}")
    extra = str(params.get("extra_text", ""))
    seed = (
        int(params["seed"])
        if params.get("seed") is not None
        else variant_seed(passes.variant_id)
    )

    locked = (
        style_lock(root, passes.variant_id, passes.room_id)
        if params.get("style_lock")
        else None
    )
    reference = locked or params.get("reference")
    if reference is not None:
        ref = (root / str(reference)).resolve()
        if not ref.is_relative_to(root.resolve()) or not ref.is_file():
            raise ValueError(f"reference {reference!r} is not an image in this project")
    if backend == "qwen_controlnet":
        reference = locked = None  # it takes no image besides its controls

    prompt = for_backend(
        build_prompt(r, passes.room_id, lighting, extra), backend, str(s.get("control", "")),
        reference is not None,
    )  # fmt: skip
    folder = root / "renders" / render_id
    n = 1 + max((int(p.stem) for p in (folder / "outputs").glob("*.png")), default=0)
    out = folder / "outputs" / f"{n}.png"
    job: Job = {
        "backend": backend, "prompt": prompt, "negative_prompt": NEGATIVE, "seed": seed,
        "width": passes.camera.width, "height": passes.camera.height, "strengths": s,
        "beauty": str(folder / "beauty.png"), "depth": str(folder / "depth_control.png"),
        "edges": str(folder / "edges.png"),
        "reference": str(root / str(reference)) if reference else None, "out": str(out),
    }  # fmt: skip
    report = run_backend(job, folder / "outputs" / f"{n}.job.json")
    result = RenderOutput(
        id=str(n),
        render_id=render_id,
        variant_id=passes.variant_id,
        room_id=passes.room_id,
        image=str(out.relative_to(root)),
        backend=backend,
        model=" + ".join(BACKENDS[backend][0]),
        seed=seed,
        prompt=prompt,
        negative_prompt=NEGATIVE,
        strengths=s,
        lighting=lighting,
        extra_text=extra,
        reference=str(reference) if reference else None,
        style_lock=locked,
        created=datetime.now(UTC),
        report=report,
    )
    out.with_suffix(".json").write_text(result.model_dump_json(indent=1))
    return result


def resolve_for(project_id: str, variant_id: str) -> ResolvedScene:
    v = variant_store.get(project_id, variant_id)
    return resolve(variant_store.load_base(project_id, v.base_version), v.ops)
