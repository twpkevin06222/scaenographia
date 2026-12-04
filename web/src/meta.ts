// shortcut: per-project UI state the API has no endpoint for yet (job ids, floor plan path,
// image scale) lives in localStorage, so it is per browser; move server-side when needed.
export type ProjectMeta = {
  name?: string;
  floorplan?: string; // artifact path, e.g. inputs/floorplan.png
  video?: string;
  metresPerPx: number; // floor plan image scale, set by the reference-line calibration
  mirrored?: boolean; // the home is the plan's mirror image: plan and image are shown flipped
  jobs: string[];
};

export const DEFAULT_SCALE = 0.01; // 1 px = 1 cm until the reference line is drawn

// shortcut: "calibrated" means the scale moved off the default, so a plan really drawn at exactly
// 1 px = 1 cm counts as uncalibrated; store an explicit flag if that ever matters.
export const isCalibrated = (meta: ProjectMeta) => meta.metresPerPx !== DEFAULT_SCALE;

const key = (id: string) => `scaenographia:project:${id}`;
const RECENT = "scaenographia:recent";

export function loadMeta(id: string): ProjectMeta {
  const stored = JSON.parse(localStorage.getItem(key(id)) ?? "{}") as Partial<ProjectMeta>;
  return { metresPerPx: DEFAULT_SCALE, jobs: [], ...stored };
}

export function saveMeta(id: string, patch: Partial<ProjectMeta>): ProjectMeta {
  const next = { ...loadMeta(id), ...patch };
  localStorage.setItem(key(id), JSON.stringify(next));
  const recent = recentProjects().filter((p) => p !== id);
  localStorage.setItem(RECENT, JSON.stringify([id, ...recent].slice(0, 20)));
  return next;
}

export const recentProjects = (): string[] => JSON.parse(localStorage.getItem(RECENT) ?? "[]");
