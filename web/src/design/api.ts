/** Typed calls for the design editor: openapi-fetch over the generated API types, and every scene
 * the editor draws parsed with zod first. */
import createClient from "openapi-fetch";
import { API, getJob, startJob, type JobStatus } from "../api";
import type { components, paths } from "../types/api";
import type { ResolvedScene } from "../types/scene";
import type { SavedView } from "../types/scene";
import { z } from "zod";
import type { StyleSpec } from "../types/scene";
import {
  daylightSchema,
  mappedStyleSchema,
  materialSchema,
  regionPlanSchema,
  resolvedSchema,
  styleSchema,
  styleSpecSchema,
  tidiedSchema,
  variantSchema,
  type Op,
  type Region,
  type Unresolved,
  type VariantInfo,
} from "./schema";

const client = createClient<paths>({ baseUrl: API });

type Result<T> = { data?: T; error?: unknown; response: Response };

async function unwrap<T>(call: Promise<Result<T>>): Promise<T> {
  const { data, error, response } = await call;
  if (error !== undefined || data === undefined) {
    const detail = (error as { detail?: unknown } | undefined)?.detail;
    const text = typeof detail === "string" ? detail : JSON.stringify(detail ?? error);
    throw new Error(`${response.status}: ${text}`);
  }
  return data;
}

const resolved = (data: unknown): ResolvedScene => resolvedSchema.parse(data);
const variant = (data: unknown): VariantInfo => variantSchema.parse(data);

export type Variants = { bases: number[]; variants: VariantInfo[] };

export async function listVariants(projectId: string): Promise<Variants> {
  const path = { project_id: projectId };
  const [bases, variants] = await Promise.all([
    unwrap(client.GET("/projects/{project_id}/bases", { params: { path } })),
    unwrap(client.GET("/projects/{project_id}/variants", { params: { path } })),
  ]);
  return { bases, variants: variants.map(variant) };
}

export const createVariant = async (projectId: string, name: string) =>
  variant(
    await unwrap(
      client.POST("/projects/{project_id}/variants", { params: { path: { project_id: projectId } }, body: { name } }),
    ),
  );

export const duplicateVariant = async (projectId: string, variantId: string, name: string) =>
  variant(
    await unwrap(
      client.POST("/projects/{project_id}/variants/{variant_id}/duplicate", {
        params: { path: { project_id: projectId, variant_id: variantId } },
        body: { name },
      }),
    ),
  );

export const renameVariant = async (projectId: string, variantId: string, name: string) =>
  variant(
    await unwrap(
      client.PATCH("/projects/{project_id}/variants/{variant_id}", {
        params: { path: { project_id: projectId, variant_id: variantId } },
        body: { name },
      }),
    ),
  );

export async function deleteVariant(projectId: string, variantId: string): Promise<void> {
  const { response } = await client.DELETE("/projects/{project_id}/variants/{variant_id}", {
    params: { path: { project_id: projectId, variant_id: variantId } },
  });
  if (!response.ok) throw new Error(`${response.status}: could not delete the variant`);
}

/** A first base scene: the current (vectorized, corrected) plan, or an empty one. */
export async function createBase(projectId: string, from: "plan" | "empty"): Promise<void> {
  const path = { project_id: projectId };
  if (from === "plan") {
    await unwrap(client.POST("/projects/{project_id}/bases/from-scene", { params: { path } }));
    return;
  }
  const empty = {
    units: "m" as const,
    north_deg: 0,
    walls: [],
    openings: [],
    rooms: [],
    objects: [],
    annotations: [],
    materials: [],
    styles: [],
    lights: [],
    version: 1,
  };
  await unwrap(client.POST("/projects/{project_id}/bases", { params: { path }, body: empty }));
}

const variantPath = (projectId: string, variantId: string) => ({
  params: { path: { project_id: projectId, variant_id: variantId } },
});

export type SceneDiff = components["schemas"]["SceneDiff"];

/** What variant b changes relative to variant a, by id. */
export const diffVariants = async (projectId: string, a: string, b: string): Promise<SceneDiff> =>
  unwrap(
    client.GET("/projects/{project_id}/variants/diff", {
      params: { path: { project_id: projectId }, query: { a, b } },
    }),
  );

export const getResolved = async (projectId: string, variantId: string) =>
  resolved(
    await unwrap(
      client.GET("/projects/{project_id}/variants/{variant_id}/resolved", variantPath(projectId, variantId)),
    ),
  );

export const applyOps = async (projectId: string, variantId: string, ops: Op[]) =>
  resolved(
    await unwrap(
      client.POST("/projects/{project_id}/variants/{variant_id}/ops", {
        ...variantPath(projectId, variantId),
        body: ops,
      }),
    ),
  );

export const previewOps = async (projectId: string, variantId: string, ops: Op[]) =>
  resolved(
    await unwrap(
      client.POST("/projects/{project_id}/variants/{variant_id}/ops/preview", {
        ...variantPath(projectId, variantId),
        body: ops,
      }),
    ),
  );

/** The op that closes a drafted plan's small wall gaps (not applied), and the ends it left open. */
export const tidyWalls = async (projectId: string, variantId: string) =>
  tidiedSchema.parse(
    await unwrap(
      client.POST("/projects/{project_id}/variants/{variant_id}/tidy-walls", variantPath(projectId, variantId)),
    ),
  );
export type { Unresolved };

export const undo = async (projectId: string, variantId: string) =>
  resolved(
    await unwrap(client.POST("/projects/{project_id}/variants/{variant_id}/undo", variantPath(projectId, variantId))),
  );

export const redo = async (projectId: string, variantId: string) =>
  resolved(
    await unwrap(client.POST("/projects/{project_id}/variants/{variant_id}/redo", variantPath(projectId, variantId))),
  );

/** The furniture catalogue: curated entries plus this machine's (fetched, made from references,
 * imported). Paths in it ("assets/...") are served by the API. */
export const loadCatalog = () => unwrap(client.GET("/catalog"));
export type CatalogItem = Awaited<ReturnType<typeof loadCatalog>>[string];

/** The object's own asset, else its category's: the curated entry keyed by the category, else
 * any entry of that category. */
export function itemFor(catalog: Record<string, CatalogItem>, assetId: string | null, category: string) {
  const own = assetId ? catalog[assetId] : undefined;
  return own ?? catalog[category] ?? Object.values(catalog).find((c) => c.category === category);
}

/** Run a worker stage and wait for it; rejects with the stage's error. */
export async function runJob(
  projectId: string,
  stage: string,
  params: object,
  onProgress?: (s: JobStatus) => void,
): Promise<unknown> {
  const { job_id } = await startJob(projectId, stage, params);
  for (;;) {
    await new Promise((r) => setTimeout(r, 1000));
    const s = await getJob(job_id);
    onProgress?.(s);
    if (s.status === "finished") return s.result;
    if (s.status === "failed" || s.status === "stopped" || s.status === "canceled")
      throw new Error(s.error?.trim().split("\n").pop() ?? `${stage} ${s.status}`);
  }
}

export async function uploadModel(projectId: string, file: File): Promise<string> {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch(`${API}/projects/${projectId}/models`, { method: "POST", body: form });
  if (!res.ok) throw new Error(`${res.status}: ${await res.text()}`);
  return ((await res.json()) as { file: string }).file;
}

export type SpatialPrompt = {
  region: Region | null;
  text: string;
  reference_image_ids: string[];
  selected_ids: string[];
};

/** Ask the local VLM what to do in a region; returns candidate ops per tool call, unsaved. */
export const regionPrompt = async (projectId: string, variantId: string, prompt: SpatialPrompt) =>
  regionPlanSchema.parse(
    await unwrap(
      client.POST("/projects/{project_id}/region-prompt", {
        params: { path: { project_id: projectId } },
        body: { variant_id: variantId, ...prompt },
      }),
    ),
  );

export type Ref = { id: string; path: string };

export const listReferences = (projectId: string) =>
  unwrap(client.GET("/projects/{project_id}/references", { params: { path: { project_id: projectId } } }));

export async function deleteReference(projectId: string, referenceId: string): Promise<void> {
  const { response } = await client.DELETE("/projects/{project_id}/references/{reference_id}", {
    params: { path: { project_id: projectId, reference_id: referenceId } },
  });
  if (!response.ok) throw new Error(`${response.status}: could not delete the reference image`);
}

export async function uploadReference(projectId: string, file: File): Promise<string> {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch(`${API}/projects/${projectId}/references`, { method: "POST", body: form });
  if (!res.ok) throw new Error(`${res.status}: ${await res.text()}`);
  const { id } = (await res.json()) as { id: string };
  return id;
}

export const saveViews = async (projectId: string, variantId: string, views: SavedView[]) =>
  variant(
    await unwrap(
      client.PUT("/projects/{project_id}/variants/{variant_id}/views", {
        ...variantPath(projectId, variantId),
        body: views,
      }),
    ),
  );

/** One wall's GLB; the key changes only when the wall does, so the URL is cached for good. */
export const wallGlbUrl = (projectId: string, variantId: string, key: string) =>
  `${API}/projects/${projectId}/variants/${variantId}/walls/${key}.glb`;

/** The material and style libraries (curated + fetched). Texture paths ("assets/...") are served
 * by the API. */
export const loadMaterials = async () =>
  z.record(z.string(), materialSchema).parse(await unwrap(client.GET("/materials")));
export const loadStyles = async () => z.record(z.string(), styleSchema).parse(await unwrap(client.GET("/styles")));

/** Reference photos (+ a brief) -> a StyleSpec, read by the local VLM. */
export const readStyle = async (projectId: string, referenceImageIds: string[], text: string) =>
  styleSpecSchema.parse(
    await unwrap(
      client.POST("/projects/{project_id}/style-spec", {
        params: { path: { project_id: projectId } },
        body: { reference_image_ids: referenceImageIds, text },
      }),
    ),
  );

/** StyleSpec -> materials, deterministically on the server; nothing is saved. */
export const mapStyle = async (projectId: string, variantId: string, spec: StyleSpec) =>
  mappedStyleSchema.parse(
    await unwrap(client.POST("/styles/map", { body: { spec, project_id: projectId, variant_id: variantId } })),
  );

/** The sun over `date` (YYYY-MM-DD, default today) at the variant's site, as plan directions. */
export const loadDaylight = async (projectId: string, variantId: string, date?: string) =>
  daylightSchema.parse(
    await unwrap(
      client.GET("/projects/{project_id}/variants/{variant_id}/daylight", {
        params: { path: { project_id: projectId, variant_id: variantId }, query: { date: date ?? null } },
      }),
    ),
  );

export type RenderBackend = components["schemas"]["BackendInfo"];
export type RenderCamera = { eye: number[]; target: number[]; fov_deg: number; width: number; height: number };

export const listRenders = (projectId: string) =>
  unwrap(client.GET("/projects/{project_id}/renders", { params: { path: { project_id: projectId } } }));

export const renderBackends = () => unwrap(client.GET("/render/backends"));

export const approveRender = (projectId: string, renderId: string, outputId: string, approved: boolean) =>
  unwrap(
    client.PUT("/projects/{project_id}/renders/{render_id}/outputs/{output_id}/approved", {
      params: { path: { project_id: projectId, render_id: renderId, output_id: outputId } },
      body: { approved },
    }),
  );

/** This project's concept renders waiting or running, with their progress. */
export const listRenderJobs = (projectId: string) =>
  unwrap(client.GET("/projects/{project_id}/render-jobs", { params: { path: { project_id: projectId } } }));
export type RenderJob = Awaited<ReturnType<typeof listRenderJobs>>[number];

/** Delete one image (outputId) or a whole view with its images. */
export async function deleteRender(projectId: string, renderId: string, outputId?: string): Promise<void> {
  const { response } = await (outputId === undefined
    ? client.DELETE("/projects/{project_id}/renders/{render_id}", {
        params: { path: { project_id: projectId, render_id: renderId } },
      })
    : client.DELETE("/projects/{project_id}/renders/{render_id}/outputs/{output_id}", {
        params: { path: { project_id: projectId, render_id: renderId, output_id: outputId } },
      }));
  if (!response.ok) throw new Error(`${response.status}: could not delete the render`);
}

/** Store the passes of one view (see capture.ts); returns the new render's id. */
export async function uploadRender(
  projectId: string,
  meta: { variant_id: string; view: string | null; camera: RenderCamera; legend: Record<number, string> },
  passes: { beauty: Blob; normals: Blob; ids: Blob; depth: Blob },
): Promise<string> {
  const form = new FormData();
  form.append("meta", JSON.stringify(meta));
  form.append("beauty", passes.beauty, "beauty.png");
  form.append("normals", passes.normals, "normals.png");
  form.append("ids", passes.ids, "ids.u16");
  form.append("depth", passes.depth, "depth.f32");
  const res = await fetch(`${API}/projects/${projectId}/renders`, { method: "POST", body: form });
  if (!res.ok) throw new Error(`${res.status}: ${await res.text()}`);
  return ((await res.json()) as { id: string }).id;
}
export type RenderEntry = Awaited<ReturnType<typeof listRenders>>[number];
export type RenderOutput = RenderEntry["outputs"][number];

/** The last calibrate run, or null if there has been none. */
export async function getCalibration(projectId: string) {
  const { data, response } = await client.GET("/projects/{project_id}/calibration", {
    params: { path: { project_id: projectId } },
  });
  if (response.status === 404) return null;
  if (!data) throw new Error(`${response.status}: calibration not loaded`);
  return data;
}
export type Calibration = NonNullable<Awaited<ReturnType<typeof getCalibration>>>;
export type Measurement = Calibration["measurements"][number];
export type CameraPoint = Calibration["cameras"][number];

/** Accept measurements: a new as-built base, with the variants rebased onto it. */
export const acceptCalibration = (projectId: string, ids: string[]) =>
  unwrap(
    client.POST("/projects/{project_id}/calibration/accept", {
      params: { path: { project_id: projectId } },
      body: { ids },
    }),
  );

export async function uploadRoomplan(projectId: string, file: File): Promise<void> {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch(`${API}/projects/${projectId}/roomplan`, { method: "POST", body: form });
  if (!res.ok) throw new Error(`${res.status}: ${await res.text()}`);
}
