import { create } from "zustand";
import { mirror, normalize, rescale } from "./lib/geometry";
import type { Scene } from "./types/legacy_scene";

export type Tool = "select" | "wall" | "door" | "window" | "reference";
export type Selection = { kind: "wall" | "opening" | "room" | "object"; id: string } | null;
/** One undo step. Image scale and mirroring are included so undoing them restores the image too. */
type Snapshot = { scene: Scene; metresPerPx: number; mirrored: boolean };

const EMPTY: Scene = { units: "m", walls: [], openings: [], rooms: [], capture: null, objects: [], version: 1 };
const HISTORY = 200;

type State = Snapshot & {
  past: Snapshot[];
  future: Snapshot[];
  dirty: boolean;
  selection: Selection;
  tool: Tool;
  load: (scene: Scene, metresPerPx: number, mirrored: boolean) => void;
  /** Apply an edit as one undo step. */
  commit: (edit: (s: Scene) => Scene) => void;
  /** Reference line: scale traced geometry and the floor plan image together, as one undo step. */
  calibrate: (factor: number) => void;
  /** Flip the plan and its image left-right about x = axis (the image's centre line). */
  mirrorPlan: (axis: number) => void;
  /** Start a drag: snapshot once, then `preview` each move without filling the history. */
  beginDrag: () => void;
  preview: (edit: (s: Scene) => Scene) => void;
  undo: () => void;
  redo: () => void;
  markSaved: () => void;
  select: (selection: Selection) => void;
  setTool: (tool: Tool) => void;
};

const snap = (s: Snapshot): Snapshot => ({ scene: s.scene, metresPerPx: s.metresPerPx, mirrored: s.mirrored });
const pushed = (s: State) => ({ past: [...s.past, snap(s)].slice(-HISTORY), future: [], dirty: true });

/** The single scene both the 2D editor and the 3D viewer render; edits in either show in both. */
export const useStore = create<State>((set, get) => ({
  scene: EMPTY,
  metresPerPx: 0.01,
  mirrored: false,
  past: [],
  future: [],
  dirty: false,
  selection: null,
  tool: "select",
  load: (scene, metresPerPx, mirrored) =>
    set({ scene, metresPerPx, mirrored, past: [], future: [], dirty: false, selection: null }),
  commit: (edit) => set((s) => ({ ...pushed(s), scene: normalize(edit(s.scene)) })),
  calibrate: (factor) =>
    set((s) => ({ ...pushed(s), scene: rescale(s.scene, factor), metresPerPx: s.metresPerPx * factor })),
  mirrorPlan: (axis) => set((s) => ({ ...pushed(s), scene: mirror(s.scene, axis), mirrored: !s.mirrored })),
  beginDrag: () => set(pushed),
  preview: (edit) => set((s) => ({ scene: normalize(edit(s.scene)) })),
  undo: () => {
    const s = get();
    if (s.past.length === 0) return;
    set({ ...s.past[s.past.length - 1], past: s.past.slice(0, -1), future: [snap(s), ...s.future], dirty: true });
  },
  redo: () => {
    const s = get();
    if (s.future.length === 0) return;
    set({ ...s.future[0], future: s.future.slice(1), past: [...s.past, snap(s)], dirty: true });
  },
  markSaved: () => set({ dirty: false }),
  select: (selection) => set({ selection }),
  setTool: (tool) => set({ tool }),
}));
