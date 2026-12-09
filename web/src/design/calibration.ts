/** Plan calibration state shared by the review panel and the plan overlay. */
import { create } from "zustand";
import type { Calibration, CameraPoint } from "./api";
import type { Vec2 } from "./plan";

/** A manual correspondence: a point on the survey overlay, then where it belongs on the plan. */
export type Pair = { from: Vec2; to: Vec2 | null };

type State = {
  data: Calibration | null;
  /** The measurement drawn emphasised on the plan. */
  highlight: string | null;
  showPath: boolean;
  frame: CameraPoint | null;
  picking: boolean;
  pairs: Pair[];
  set: (patch: Partial<Omit<State, "set" | "addPoint">>) => void;
  /** A click while picking: starts a pair, or finishes the open one. */
  addPoint: (p: Vec2) => void;
};

export const useCalibration = create<State>((set) => ({
  data: null,
  highlight: null,
  showPath: false,
  frame: null,
  picking: false,
  pairs: [],
  set: (patch) => set(patch),
  addPoint: (p) =>
    set((s) => {
      const last = s.pairs.at(-1);
      if (last && !last.to) return { pairs: [...s.pairs.slice(0, -1), { from: last.from, to: p }] };
      return s.pairs.length >= 3 ? s : { pairs: [...s.pairs, { from: p, to: null }] };
    }),
}));

/** The camera nearest to a plan point. */
export function nearestCamera(cameras: CameraPoint[], p: Vec2): CameraPoint | null {
  let best: CameraPoint | null = null;
  let bestD = Infinity;
  for (const c of cameras) {
    const d = (c.x - p[0]) ** 2 + (c.y - p[1]) ** 2;
    if (d < bestD) [best, bestD] = [c, d];
  }
  return best;
}
