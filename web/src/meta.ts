import { getMeta, patchMeta } from "./api";

/** Per-project editor settings, stored by the API (GET/PATCH /projects/<id>/meta). */
export type ProjectMeta = {
  name?: string;
  floorplan?: string; // artifact path, e.g. inputs/floorplan.png
  video?: string;
  metresPerPx: number; // floor plan image scale, set by the reference-line calibration
  mirrored?: boolean; // the home is the plan's mirror image: plan and image are shown flipped
  jobs: string[]; // newest first
  // Design editor: plan image underlay and manual dimension lines (metres).
  underlayOpacity?: number;
  underlayRotation?: number; // degrees, about the image's top-left corner
  underlayOffset?: [number, number]; // where that corner sits on the plan
  dimensions?: [[number, number], [number, number]][];
};
export type MetaPatch = Partial<Omit<ProjectMeta, "name">>;

export const DEFAULT_SCALE = 0.01; // 1 px = 1 cm until the reference line is drawn

// shortcut: "calibrated" means the scale moved off the default, so a plan really drawn at exactly
// 1 px = 1 cm counts as uncalibrated; store an explicit flag if that ever matters.
export const isCalibrated = (meta: ProjectMeta) => meta.metresPerPx !== DEFAULT_SCALE;

const withDefaults = (m: Record<string, unknown>): ProjectMeta => ({ metresPerPx: DEFAULT_SCALE, jobs: [], ...m });

// Settings used to live in this browser's localStorage; the first load sends them to the server.
const legacyKey = (id: string) => `scaenographia:project:${id}`;
const RECENT = "scaenographia:recent";
const NAMES = "scaenographia:names";

export async function loadMeta(id: string): Promise<ProjectMeta> {
  let meta = await getMeta(id);
  const legacy = localStorage.getItem(legacyKey(id));
  if (legacy) {
    const old = Object.entries(JSON.parse(legacy) as Record<string, unknown>);
    // the server wins; the name is the server's project name
    const missing = Object.fromEntries(old.filter(([k]) => k !== "name" && !(k in meta)));
    if (Object.keys(missing).length) meta = await patchMeta(id, missing);
    localStorage.removeItem(legacyKey(id));
  }
  if (typeof meta.name === "string") rememberProject(id, meta.name);
  return withDefaults(meta);
}

export const saveMeta = (id: string, patch: MetaPatch) => patchMeta(id, patch).then(withDefaults);

/** This browser's recently opened projects (a per-browser list on purpose), with their names. */
export function recentProjects(): { id: string; name: string }[] {
  const names = JSON.parse(localStorage.getItem(NAMES) ?? "{}") as Record<string, string>;
  const ids = JSON.parse(localStorage.getItem(RECENT) ?? "[]") as string[];
  // names of projects opened before the settings moved server-side are in their legacy entry
  const legacyName = (id: string) =>
    (JSON.parse(localStorage.getItem(legacyKey(id)) ?? "{}") as { name?: string }).name;
  return ids.map((id) => ({ id, name: names[id] ?? legacyName(id) ?? id }));
}

export function rememberProject(id: string, name: string) {
  const names = JSON.parse(localStorage.getItem(NAMES) ?? "{}") as Record<string, string>;
  localStorage.setItem(NAMES, JSON.stringify({ ...names, [id]: name }));
  const ids = (JSON.parse(localStorage.getItem(RECENT) ?? "[]") as string[]).filter((p) => p !== id);
  localStorage.setItem(RECENT, JSON.stringify([id, ...ids].slice(0, 20)));
}
