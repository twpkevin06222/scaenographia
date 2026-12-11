import type { components } from "./types/api";
import type { Project, Scene } from "./types/legacy_scene";

// 8080: port 8000 belongs to the local vLLM server (infra/llm/serve.sh).
export const API = (import.meta.env.VITE_API_URL as string | undefined) ?? "http://localhost:8080";

export type JobStatus = {
  id: string;
  stage: string | null;
  project_id: string | null;
  status: string | null;
  progress: number | null;
  message: string | null;
  peak_vram_mb: number | null;
  result: unknown;
  error: string | null;
};

export const STAGES = ["vectorize_floorplan", "extract_frames", "reconstruct", "layout", "register", "splat"] as const;

async function json<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const body = await res.text();
    let detail = body;
    try {
      const parsed = (JSON.parse(body) as { detail?: unknown }).detail;
      detail = typeof parsed === "string" ? parsed : JSON.stringify(parsed, null, 1);
    } catch {
      // not JSON: keep the raw text
    }
    throw new Error(`${res.status} ${res.statusText}: ${detail}`);
  }
  return res.json() as Promise<T>;
}

export const artifactUrl = (projectId: string, path: string) => `${API}/projects/${projectId}/artifacts/${path}`;

/** scene/registration.json: the last register run's fit, accepted or refused, in plan metres. */
export type Fit = {
  accepted: boolean;
  reason: string | null;
  scale: number;
  yaw_deg: number;
  inlier_ratio: number;
  median_residual_m: number;
  cameras_inside: number;
  /** Missing in reports written before walls outside the plan were left out of the score. */
  outside_ratio?: number;
  video_walls: [number, number, number, number][];
  /** SpatialLM's doors and windows on the plan; missing in reports from before they were added. */
  video_openings?: VideoOpening[];
  cameras: [number, number][];
};

export type VideoOpening = {
  type: "door" | "window";
  segment: [number, number, number, number];
  width: number;
  height: number;
  sill: number;
};

/** null until register has run (or the report predates fit checks, which lack video_walls). */
export const getFit = (projectId: string) =>
  fetch(artifactUrl(projectId, "scene/registration.json"), { cache: "no-store" })
    .then((r) => (r.ok ? r.json() : null))
    .then((f) => (f && "video_walls" in f ? (f as Fit) : null));

export type ProjectInfo = components["schemas"]["ProjectInfo"];
export const listProjects = () => fetch(`${API}/projects`, { cache: "no-store" }).then(json<ProjectInfo[]>);

export const renameProject = (projectId: string, name: string) =>
  fetch(`${API}/projects/${projectId}`, {
    method: "PATCH",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ name }),
  }).then(json<ProjectInfo>);

export const createProject = (name: string) =>
  fetch(`${API}/projects`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ name }),
  }).then(json<Project>);

export function uploadFloorplan(projectId: string, file: File) {
  const form = new FormData();
  form.append("file", file);
  return fetch(`${API}/projects/${projectId}/floorplan`, { method: "POST", body: form }).then(
    json<{ path: string; bytes: number }>,
  );
}

/** Raw-body upload (the API streams it to disk); XHR because fetch has no upload progress. */
export function uploadVideo(projectId: string, file: File, onProgress: (fraction: number) => void) {
  return new Promise<{ path: string; bytes: number }>((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `${API}/projects/${projectId}/video?filename=${encodeURIComponent(file.name)}`);
    xhr.setRequestHeader("content-type", "application/octet-stream");
    xhr.upload.onprogress = (e) => e.lengthComputable && onProgress(e.loaded / e.total);
    xhr.onload = () =>
      xhr.status < 300
        ? resolve(JSON.parse(xhr.responseText) as { path: string; bytes: number })
        : reject(new Error(`${xhr.status}: ${xhr.responseText}`));
    xhr.onerror = () => reject(new Error("network error during upload"));
    xhr.send(file);
  });
}

/** Queue a stage; with `after` (a job id) it waits for that job and is blocked if it fails. */
export const startJob = (projectId: string, stage: string, params: object = {}, after?: string) =>
  fetch(`${API}/projects/${projectId}/jobs/${stage}${after ? `?after=${after}` : ""}`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(params),
  }).then(json<{ job_id: string }>);

/** Stages that turn the uploaded video into a registered capture, in order. */
export const VIDEO_PIPELINE = ["extract_frames", "reconstruct", "layout", "register"] as const;

export const getJob = (jobId: string) => fetch(`${API}/jobs/${jobId}`).then(json<JobStatus>);

export const getScene = (projectId: string) => fetch(`${API}/projects/${projectId}/scene`).then(json<Scene>);

/** Catalogue assets ("assets/...") are served by the API; anything else is a project artifact. */
export const assetUrl = (projectId: string, asset: string) =>
  asset.startsWith("assets/") ? `${API}/${asset}` : artifactUrl(projectId, asset);

/** Prompt -> local LLM -> placement solver; the server saves and returns the new scene. */
export const promptScene = (projectId: string, prompt: string, scene: Scene) =>
  fetch(`${API}/projects/${projectId}/prompt`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ prompt, scene }),
  }).then(json<{ scene: Scene; applied: string[] }>);

export type SceneVersion = { version: number; created_at: string; source: string; note: string | null };

/** Every saved version of the scene, oldest first. */
export const getHistory = (projectId: string) =>
  fetch(`${API}/projects/${projectId}/scene/versions`, { cache: "no-store" }).then(json<SceneVersion[]>);

/** Make an earlier version the latest again (saved as a new version); returns that scene. */
export const restoreVersion = (projectId: string, version: number) =>
  fetch(`${API}/projects/${projectId}/scene/versions/${version}/restore`, { method: "POST" }).then(json<Scene>);

/** The project's saved editor settings, plus its name; see meta.ts for defaults. */
export const getMeta = (projectId: string) =>
  fetch(`${API}/projects/${projectId}/meta`, { cache: "no-store" }).then(json<Record<string, unknown>>);

/** Merge settings into the project's (fields left out are kept); returns them all. */
export const patchMeta = (projectId: string, patch: object) =>
  fetch(`${API}/projects/${projectId}/meta`, {
    method: "PATCH",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(patch),
  }).then(json<Record<string, unknown>>);

export const putScene = (projectId: string, scene: Scene) =>
  fetch(`${API}/projects/${projectId}/scene`, {
    method: "PUT",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(scene),
  }).then(json<Scene>);
