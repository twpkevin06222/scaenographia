/** Drawing and pointer helpers for the plan editor. Geometry itself (wall outlines, joins, cut-outs,
 * swings, rooms, poses) comes from the resolved scene; these only turn it into SVG and turn the
 * pointer into op parameters. Plan units are metres; SVG y points down, same as plan y. */
import type { Op, Region } from "./schema.ts";
import type { ResolvedScene, RoomAnchor, Shape, Swing, Wall, WallAnchor } from "../types/scene.ts";
import { formatLength, type Units } from "../lib/units.ts";

type Anchor = WallAnchor | RoomAnchor;

export type Vec2 = [number, number];

export const GRID = 0.05; // metres
export const ANGLE_STEP = 45; // degrees

const fmt = (n: number) => +n.toFixed(4);
const ringPath = (ring: Vec2[]) => ring.map(([x, y], i) => `${i ? "L" : "M"}${fmt(x)} ${fmt(y)}`).join("") + "Z";

/** SVG path data for a polygon with holes (draw with fill-rule evenodd). */
export const shapePath = (s: Shape) => [s.exterior, ...s.holes].map(ringPath).join("");

const polar = (c: Vec2, r: number, deg: number): Vec2 => [
  c[0] + r * Math.cos((deg * Math.PI) / 180),
  c[1] + r * Math.sin((deg * Math.PI) / 180),
];

/** A door swing as drawn on plan: the arc and the open leaf. `closedEnd` is the jamb opposite the
 * hinge; the leaf is drawn at the arc end away from it. */
export function swingPaths(s: Swing, closedEnd: Vec2): { arc: string; leaf: [Vec2, Vec2] } {
  const span = (((s.end_deg - s.start_deg) % 360) + 360) % 360;
  const start = polar(s.hinge, s.radius, s.start_deg);
  const end = polar(s.hinge, s.radius, s.end_deg);
  const leafEnd = dist(start, closedEnd) < dist(end, closedEnd) ? end : start;
  const arc = `M${fmt(start[0])} ${fmt(start[1])}A${fmt(s.radius)} ${fmt(s.radius)} 0 ${span > 180 ? 1 : 0} 1 ${fmt(end[0])} ${fmt(end[1])}`;
  return { arc, leaf: [s.hinge, leafEnd] };
}

export const dist = (a: Vec2, b: Vec2) => Math.hypot(a[0] - b[0], a[1] - b[1]);
export const add = (a: Vec2, b: Vec2): Vec2 => [a[0] + b[0], a[1] + b[1]];
export const sub = (a: Vec2, b: Vec2): Vec2 => [a[0] - b[0], a[1] - b[1]];

/** Where p falls on segment a-b: distance along it (unclamped), the clamped foot, distance off. */
export function project(p: Vec2, a: Vec2, b: Vec2) {
  const length = dist(a, b);
  const u: Vec2 = [(b[0] - a[0]) / length, (b[1] - a[1]) / length];
  const along = (p[0] - a[0]) * u[0] + (p[1] - a[1]) * u[1];
  const t = Math.min(Math.max(along, 0), length);
  const foot: Vec2 = [a[0] + u[0] * t, a[1] + u[1] * t];
  return { along, foot, off: dist(p, foot), length };
}

export type Snap = { p: Vec2; kind: "end" | "wall" | "angle" | "grid" };

const grid = (v: number) => Math.round(v / GRID) * GRID;

/** Snap a pointer position for wall drawing: wall ends, then a point on a wall (T-junction),
 * then (when drawing from `from`) 45-degree angles with a grid length, else the grid. */
export function snapPoint(p: Vec2, walls: Wall[], tol: number, from: Vec2 | null = null): Snap {
  let best: Snap | null = null;
  let bestD = tol;
  for (const w of walls)
    for (const end of [w.a, w.b]) {
      const d = dist(p, end);
      if (d <= bestD) [best, bestD] = [{ p: end, kind: "end" }, d];
    }
  if (best) return best;
  for (const w of walls) {
    const { foot, off } = project(p, w.a, w.b);
    if (off <= bestD) [best, bestD] = [{ p: foot, kind: "wall" }, off];
  }
  if (best) return best;
  if (from) {
    const d = sub(p, from);
    const step = (ANGLE_STEP * Math.PI) / 180;
    const angle = Math.round(Math.atan2(d[1], d[0]) / step) * step;
    const length = grid(Math.hypot(d[0], d[1]));
    return { p: [from[0] + length * Math.cos(angle), from[1] + length * Math.sin(angle)], kind: "angle" };
  }
  return { p: [grid(p[0]), grid(p[1])], kind: "grid" };
}

/** The wall nearest p within tol, and the opening offset that centres an opening of `width` on p. */
export function snapOpening(p: Vec2, walls: Wall[], tol: number, width: number) {
  let best: { wall: Wall; offset: number } | null = null;
  let bestD = tol;
  for (const wall of walls) {
    const { along, off, length } = project(p, wall.a, wall.b);
    if (off > bestD || length < width) continue;
    bestD = off;
    best = { wall, offset: +Math.min(Math.max(along - width / 2, 0), length - width).toFixed(3) };
  }
  return best;
}

/** A dimension label: the line offset to one side of a-b, and the text position and angle (kept
 * upright). */
export function dimension(a: Vec2, b: Vec2, offset: number, units: Units = "metric") {
  const length = dist(a, b);
  const n: Vec2 = [-(b[1] - a[1]) / length, (b[0] - a[0]) / length];
  const shift: Vec2 = [n[0] * offset, n[1] * offset];
  const [p, q] = [add(a, shift), add(b, shift)];
  let angle = (Math.atan2(b[1] - a[1], b[0] - a[0]) * 180) / Math.PI;
  if (angle > 90) angle -= 180;
  if (angle <= -90) angle += 180;
  const mid: Vec2 = [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2];
  return { p, q, mid, angle, text: formatLength(length, units) };
}

/** `id` marks a hand-drawn one (its index in the project's dimension lines), so it can be selected. */
export type Dim = { a: Vec2; b: Vec2; offset: number; always?: boolean; id?: string };

/** The dimensions to draw at `px` metres per screen pixel, labels `fontPx` high: longest first, a
 * wall's only where its label fits along it and clears every label already placed, so short wall
 * pieces show as you zoom in instead of piling up. `always` ones (drawn by hand) always show. */
export function legibleDimensions(dims: Dim[], px: number, fontPx = 10, units: Units = "metric") {
  const placed: { x0: number; y0: number; x1: number; y1: number }[] = [];
  const out: (ReturnType<typeof dimension> & { id?: string })[] = [];
  const order = dims
    .filter((d) => dist(d.a, d.b) > 1e-6)
    .sort((d, e) => Number(e.always ?? false) - Number(d.always ?? false) || dist(e.a, e.b) - dist(d.a, d.b));
  for (const d of order) {
    const dm = dimension(d.a, d.b, d.offset, units);
    const along = (dm.text.length * 0.6 * fontPx + 4) * px; // label width, a little padding
    const across = 1.2 * fontPx * px;
    if (!d.always && along > dist(d.a, d.b)) continue;
    const t = (dm.angle * Math.PI) / 180;
    const [c, s] = [Math.abs(Math.cos(t)), Math.abs(Math.sin(t))];
    const [hx, hy] = [(c * along + s * across) / 2, (s * along + c * across) / 2];
    const box = { x0: dm.mid[0] - hx, y0: dm.mid[1] - hy, x1: dm.mid[0] + hx, y1: dm.mid[1] + hy };
    const hits = placed.some((o) => box.x0 < o.x1 && o.x0 < box.x1 && box.y0 < o.y1 && o.y0 < box.y1);
    if (hits && !d.always) continue;
    placed.push(box);
    out.push({ ...dm, id: d.id });
  }
  return out;
}

export const bounds = (pts: Vec2[]) => {
  const xs = pts.map((p) => p[0]);
  const ys = pts.map((p) => p[1]);
  return { x0: Math.min(...xs), y0: Math.min(...ys), x1: Math.max(...xs), y1: Math.max(...ys) };
};

let counter = 0;
/** A fresh id for a new wall, opening, room or object. */
export const newId = (prefix: string) => `${prefix}-${Date.now().toString(36)}${(counter++).toString(36)}`;

/** The draggable handles of a drawn region: a box's four corners, a line's or point's points.
 * A lasso has none: it is moved whole, or redrawn. */
export function regionHandles(r: Region): Vec2[] {
  const [a, b] = r.points;
  if (r.kind === "box" && a && b) return [a, [b[0], a[1]], b, [a[0], b[1]]];
  return r.kind === "lasso" ? [] : r.points;
}

/** The region after dragging handle `handle` (an index into regionHandles) to `to`, or, with no
 * handle, after moving the whole region by `to - from`. */
export function editRegion(r: Region, handle: number | null, from: Vec2, to: Vec2): Region {
  if (handle === null) {
    const [dx, dy] = [to[0] - from[0], to[1] - from[1]];
    return { ...r, points: r.points.map(([x, y]): Vec2 => [x + dx, y + dy]) };
  }
  if (r.kind === "box") {
    const opposite = regionHandles(r)[(handle + 2) % 4];
    return opposite ? { ...r, points: [opposite, to] } : r;
  }
  return { ...r, points: r.points.map((q, i) => (i === handle ? to : q)) };
}

/** The drawn wall's direction as seen on screen: degrees counter-clockwise from pointing right. */
export function wallAngle(a: Vec2, b: Vec2): number {
  const deg = (Math.atan2(a[1] - b[1], b[0] - a[0]) * 180) / Math.PI; // SVG y points down
  return +(((deg % 360) + 360) % 360).toFixed(1);
}

/** The far end of a wall `length` m from `a` at `deg`, the angle wallAngle reads. */
export function wallEnd(a: Vec2, length: number, deg: number): Vec2 {
  const t = (deg * Math.PI) / 180;
  return [+(a[0] + length * Math.cos(t)).toFixed(6), +(a[1] - length * Math.sin(t)).toFixed(6)];
}

/** "3.5" or "3.5, 90" or "3.5 90": a length (in the unit asked for) and an optional angle in degrees. */
export function parseLengthAngle(text: string, angle: number): { length: number; angle: number } | null {
  const [l, a, ...rest] = text
    .trim()
    .split(/[\s,]+/)
    .map(Number);
  if (rest.length || l === undefined || !(l > 0) || (a !== undefined && !Number.isFinite(a))) return null;
  return { length: l, angle: a ?? angle };
}

/** Move objects together by `delta` and turn them `turn` degrees about their joint centre, as one
 * move_object per object; each keeps its anchor kind, so wall-hung items slide along their wall. */
export function transformObjects(r: ResolvedScene, ids: string[], delta: Vec2, turn = 0): Op[] {
  const items = r.scene.objects.flatMap((o) => {
    const pose = ids.includes(o.id) ? r.poses[o.id] : undefined;
    return pose ? [{ o, pose }] : [];
  });
  const poses = items.map((it) => it.pose);
  if (poses.length === 0) return [];
  const move = (object_id: string, anchor: Anchor): Op => ({ op: "move_object", object_id, anchor });
  const [cx, cy] = [0, 1].map((i) => poses.reduce((t, p) => t + (i ? p.y : p.x), 0) / poses.length) as Vec2;
  const [c, s] = [Math.cos((turn * Math.PI) / 180), Math.sin((turn * Math.PI) / 180)];
  const yaw = (y: number) => +((((y + turn) % 360) + 360) % 360).toFixed(4);
  return items.flatMap(({ o, pose: { x, y } }) => {
    // Same rotation matrix as the SVG rotate() the plan draws yaw with.
    const p: Vec2 = [cx + (x - cx) * c - (y - cy) * s + delta[0], cy + (x - cx) * s + (y - cy) * c + delta[1]];
    const a = o.anchor;
    if (a.kind === "wall") {
      const wall = r.scene.walls.find((w) => w.id === a.wall_id);
      if (!wall) return [];
      const { along, length } = project(p, wall.a, wall.b);
      return [
        move(o.id, { ...a, offset_m: +Math.min(Math.max(along, 0), length).toFixed(3), yaw_rel: yaw(a.yaw_rel) }),
      ];
    }
    const room = r.rooms.find((rm) => rm.id === a.room_id)?.polygon;
    if (!room) return [];
    const { x0, y0, x1, y1 } = bounds(room.exterior);
    const clamp = (v: number) => +Math.min(Math.max(v, 0), 1).toFixed(4);
    return [
      move(o.id, { ...a, u: clamp((p[0] - x0) / (x1 - x0)), v: clamp((p[1] - y0) / (y1 - y0)), yaw: yaw(a.yaw) }),
    ];
  });
}
