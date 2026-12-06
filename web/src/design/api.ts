/** Typed calls for the design editor: openapi-fetch over the generated API types, and every scene
 * the editor draws parsed with zod first. */
import createClient from "openapi-fetch";
import { API } from "../api";
import type { paths } from "../types/api";
import type { ResolvedScene } from "../types/scene";
import { regionPlanSchema, resolvedSchema, variantSchema, type Op, type Region, type VariantInfo } from "./schema";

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

export const undo = async (projectId: string, variantId: string) =>
  resolved(
    await unwrap(client.POST("/projects/{project_id}/variants/{variant_id}/undo", variantPath(projectId, variantId))),
  );

export const redo = async (projectId: string, variantId: string) =>
  resolved(
    await unwrap(client.POST("/projects/{project_id}/variants/{variant_id}/redo", variantPath(projectId, variantId))),
  );

export type CatalogItem = { size: [number, number, number]; symbol?: string };

/** The furniture catalogue (category -> size and plan symbol), served with the assets. */
export async function loadCatalog(): Promise<Record<string, CatalogItem>> {
  const res = await fetch(`${API}/assets/catalog.json`);
  if (!res.ok) return {};
  const raw = (await res.json()) as Record<string, unknown>;
  return Object.fromEntries(
    Object.entries(raw).filter((e): e is [string, CatalogItem] => typeof e[1] === "object" && e[1] !== null),
  );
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

export const listReferences = (projectId: string) =>
  unwrap(client.GET("/projects/{project_id}/references", { params: { path: { project_id: projectId } } }));

export async function uploadReference(projectId: string, file: File): Promise<string> {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch(`${API}/projects/${projectId}/references`, { method: "POST", body: form });
  if (!res.ok) throw new Error(`${res.status}: ${await res.text()}`);
  const { id } = (await res.json()) as { id: string };
  return id;
}
