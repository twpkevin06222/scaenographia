// Pure plan geometry, in metres. Plan (x, y) maps to three.js world (x, z); y is up in 3D.
import type { Opening, Scene, Wall } from "../types/legacy_scene.ts";

export type Vec2 = [number, number];

export const sub = (a: Vec2, b: Vec2): Vec2 => [a[0] - b[0], a[1] - b[1]];
export const dist = (a: Vec2, b: Vec2): number => Math.hypot(a[0] - b[0], a[1] - b[1]);
export const wallLength = (w: Wall): number => dist(w.a, w.b);

export function newId(prefix: string): string {
  return `${prefix}-${crypto.randomUUID().slice(0, 8)}`;
}

/** Closest point on segment ab to p: distance along ab (metres) and distance from p. */
export function projectOnSegment(p: Vec2, a: Vec2, b: Vec2): { along: number; off: number } {
  const len = dist(a, b);
  const [ux, uy] = [(b[0] - a[0]) / len, (b[1] - a[1]) / len];
  const along = Math.min(len, Math.max(0, (p[0] - a[0]) * ux + (p[1] - a[1]) * uy));
  return { along, off: dist(p, [a[0] + ux * along, a[1] + uy * along]) };
}

export function pointAlong(w: Wall, along: number): Vec2 {
  const len = wallLength(w);
  return [w.a[0] + ((w.b[0] - w.a[0]) * along) / len, w.a[1] + ((w.b[1] - w.a[1]) * along) / len];
}

/** Nearest wall endpoint within `tol` of p, else p itself. */
export function snapToEndpoint(p: Vec2, walls: Wall[], tol: number, skip?: string): Vec2 {
  let best: Vec2 = p;
  let bestD = tol;
  for (const w of walls) {
    if (w.id === skip) continue;
    for (const q of [w.a, w.b]) {
      const d = dist(p, q);
      if (d < bestD) [best, bestD] = [[q[0], q[1]], d];
    }
  }
  return best;
}

/** Place an opening of `width` centred where p projects onto the nearest wall within `tol`. */
export function snapOpening(p: Vec2, walls: Wall[], tol: number, width: number): { wall: Wall; offset: number } | null {
  let hit: { wall: Wall; along: number; off: number } | null = null;
  for (const w of walls) {
    const { along, off } = projectOnSegment(p, w.a, w.b);
    if (off <= tol && (!hit || off < hit.off)) hit = { wall: w, along, off };
  }
  if (!hit || wallLength(hit.wall) < width) return null;
  const offset = Math.min(wallLength(hit.wall) - width, Math.max(0, hit.along - width / 2));
  return { wall: hit.wall, offset };
}

/** Keep the scene valid for the API: openings clamped onto their wall, dropped if they no longer fit. */
export function normalize(scene: Scene): Scene {
  const walls = new Map(scene.walls.map((w) => [w.id, w]));
  const openings: Opening[] = [];
  for (const o of scene.openings) {
    const w = walls.get(o.wall_id);
    if (!w) continue;
    const len = wallLength(w);
    if (o.width > len || o.sill + o.height > w.height) continue;
    openings.push({ ...o, offset: Math.min(Math.max(0, o.offset), len - o.width) });
  }
  return { ...scene, openings };
}

/**
 * Metric calibration: scale the plan frame by `factor` (real length / drawn length) in x and y.
 * Every plan position moves with it (walls, rooms, opening centres, object positions, the camera
 * trajectory, and T_video_to_plan, which gets diag(k, k, 1) applied on the left). Physical sizes
 * do not: thickness, heights, opening widths, object boxes, times.
 */
export function rescale(scene: Scene, factor: number): Scene {
  const s = (p: [number, number]): [number, number] => [p[0] * factor, p[1] * factor];
  const capture = scene.capture && {
    ...scene.capture,
    T_video_to_plan: scene.capture.T_video_to_plan.map((row, i) =>
      i < 2 ? row.map((v) => v * factor) : row,
    ) as typeof scene.capture.T_video_to_plan,
    trajectory: scene.capture.trajectory.map(([x, y, t]): [number, number, number] => [x * factor, y * factor, t]),
  };
  return normalize({
    ...scene,
    walls: scene.walls.map((w) => ({ ...w, a: s(w.a), b: s(w.b) })),
    rooms: scene.rooms.map((r) => ({ ...r, polygon: r.polygon.map(s) as typeof r.polygon })),
    openings: scene.openings.map((o) => ({ ...o, offset: (o.offset + o.width / 2) * factor - o.width / 2 })),
    objects: scene.objects.map((o) => ({ ...o, pos: [o.pos[0] * factor, o.pos[1] * factor, o.pos[2]] })),
    capture,
  });
}

/**
 * Left-right mirror about the vertical line x = axis, for a home built as the mirror image of
 * its plan. Walls keep their a->b order, so opening offsets stay valid; object yaw negates
 * (fronts face local +y). The video registration was made against the unmirrored plan, so the
 * capture and the "video" objects are dropped: rerun register.
 */
export function mirror(scene: Scene, axis: number): Scene {
  const m = (p: [number, number]): [number, number] => [2 * axis - p[0], p[1]];
  return {
    ...scene,
    walls: scene.walls.map((w) => ({ ...w, a: m(w.a), b: m(w.b) })),
    rooms: scene.rooms.map((r) => ({ ...r, polygon: r.polygon.map(m) as typeof r.polygon })),
    objects: scene.objects
      .filter((o) => o.source !== "video")
      .map((o) => ({ ...o, pos: [2 * axis - o.pos[0], o.pos[1], o.pos[2]], yaw_deg: (360 - o.yaw_deg) % 360 })),
    capture: null,
  };
}

/**
 * Wall elevation in the wall's own frame (u along a->b, v up), for THREE.Shape + extrude.
 * Doors reach the floor, so they are notches in the outline; windows are holes. Openings
 * touching the top are kept 1 mm below it so the outline never self-touches.
 */
export function wallElevation(w: Wall, openings: Opening[]): { outline: Vec2[]; holes: Vec2[][] } {
  const L = wallLength(w);
  const H = w.height;
  const top = (o: Opening) => Math.min(o.sill + o.height, H - 1e-3);
  const sorted = [...openings].sort((p, q) => p.offset - q.offset);
  const outline: Vec2[] = [[0, 0]];
  const holes: Vec2[][] = [];
  for (const o of sorted) {
    const [u0, u1] = [o.offset, o.offset + o.width];
    if (o.sill <= 1e-6) {
      outline.push([u0, 0], [u0, top(o)], [u1, top(o)], [u1, 0]);
    } else {
      holes.push([
        [u0, o.sill],
        [u1, o.sill],
        [u1, top(o)],
        [u0, top(o)],
      ]);
    }
  }
  outline.push([L, 0], [L, H], [0, H]);
  // A notch flush with either wall end would duplicate a corner; earcut dislikes repeats.
  const deduped = outline.filter((p, i) => {
    const prev = outline[i - 1];
    return !prev || dist(p, prev) > 1e-9;
  });
  return { outline: deduped, holes };
}
