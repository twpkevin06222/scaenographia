import { create } from "zustand";
import type { ResolvedScene, SavedView, Wall } from "../types/scene";
import * as api from "./api";
import type { Op, Region, RegionPlan, VariantInfo } from "./schema";

export type Tool = "select" | "wall" | "opening" | "room" | "dimension" | "calibrate" | "comment" | Region["kind"];
export const REGION_TOOLS: readonly Tool[] = ["box", "lasso", "line", "point"];

/** A prompt's answer waiting for accept or reject: one picked candidate per tool call. */
export type Proposal = { plan: RegionPlan; picks: number[] };

export const proposalOps = (p: Proposal): Op[] =>
  p.plan.calls.flatMap((call, i) => call.candidates[p.picks[i] ?? 0]?.ops ?? []);
export type OpeningType = "door" | "sliding" | "pocket" | "window" | "archway";
export type Selection = {
  kind: "wall" | "opening" | "room" | "object" | "builtin" | "light" | "issue" | "dimension" | "annotation";
  id: string;
  /** The face clicked in 3D ("wall:w1:a", "floor:r1", "object:o1:body"); `id` stays its wall,
   * room or object, which the plan highlights. */
  surface?: string;
} | null;

type State = {
  projectId: string | null;
  bases: number[];
  variants: VariantInfo[];
  variantId: string | null;
  /** The variant as saved: what the plan shows. */
  resolved: ResolvedScene | null;
  /** The variant with the pending edit applied (from /ops/preview): drawn as a ghost. */
  ghost: ResolvedScene | null;
  error: string | null;
  busy: boolean;
  tool: Tool;
  wallKind: Wall["kind"];
  openingType: OpeningType;
  selection: Selection;
  /** Objects selected together (shift-click); they move, rotate and delete as one. */
  picked: string[];
  /** The region drawn for the next prompt. */
  region: Region | null;
  proposal: Proposal | null;
  init: (projectId: string) => Promise<void>;
  refreshVariants: () => Promise<void>;
  selectVariant: (id: string) => Promise<void>;
  /** Save ops to the variant (all or nothing); false if the server rejected them. */
  apply: (ops: Op[]) => Promise<boolean>;
  /** Show these ops as a ghost (null clears it). Requests are coalesced: one in flight, the
   * newest waiting. */
  preview: (ops: Op[] | null) => void;
  undo: () => Promise<void>;
  redo: () => Promise<void>;
  setTool: (tool: Tool) => void;
  setWallKind: (kind: Wall["kind"]) => void;
  setOpeningType: (type: OpeningType) => void;
  select: (selection: Selection) => void;
  /** Add an object to the group selection, or take it out. */
  togglePick: (id: string) => void;
  setError: (error: string | null) => void;
  setRegion: (region: Region | null) => void;
  /** Show a prompt's answer (null drops it); its picked candidates are drawn as the ghost. */
  propose: (proposal: Proposal | null) => void;
  /** Replace the variant's saved views (named 3D cameras). */
  saveViews: (views: SavedView[]) => Promise<void>;
};

const message = (e: unknown) => (e instanceof Error ? e.message : String(e));

let pending: Op[] | null = null;
let inflight = false;
let generation = 0; // bumped when the ghost is cleared, so a late preview response is dropped

/** Removing structural or exterior walls always needs the user's explicit yes. */
function confirmRemovals(scene: ResolvedScene["scene"] | undefined, ops: Op[]): boolean {
  const heavy = ops.flatMap((op) => {
    if (op.op !== "remove_wall") return [];
    const w = scene?.walls.find((x) => x.id === op.wall_id);
    return w && (w.kind === "structural" || w.kind === "exterior") ? [`${w.kind} wall ${w.id}`] : [];
  });
  return (
    heavy.length === 0 ||
    confirm(`This removes ${heavy.join(", ")}. Structural and exterior walls need an engineer's check. Remove?`)
  );
}

export const useDesign = create<State>((set, get) => {
  /** Run a request that returns the variant's new resolved scene. */
  async function run(call: (projectId: string, variantId: string) => Promise<ResolvedScene>) {
    const { projectId, variantId } = get();
    if (!projectId || !variantId) return false;
    set({ busy: true });
    try {
      const resolved = await call(projectId, variantId);
      get().preview(null);
      set({ resolved, error: null });
      void get().refreshVariants();
      return true;
    } catch (e) {
      set({ error: message(e) });
      return false;
    } finally {
      set({ busy: false });
    }
  }

  async function drain() {
    inflight = true;
    while (pending) {
      const ops = pending;
      pending = null;
      const { projectId, variantId } = get();
      const gen = generation;
      if (!projectId || !variantId) break;
      try {
        const ghost = await api.previewOps(projectId, variantId, ops);
        if (gen === generation) set({ ghost });
      } catch {
        if (gen === generation) set({ ghost: null }); // an edit that does not apply has no ghost
      }
    }
    inflight = false;
  }

  return {
    projectId: null,
    bases: [],
    variants: [],
    variantId: null,
    resolved: null,
    ghost: null,
    error: null,
    busy: false,
    tool: "select",
    wallKind: "partition",
    openingType: "door",
    selection: null,
    picked: [],
    region: null,
    proposal: null,

    init: async (projectId) => {
      set({
        projectId,
        variantId: null,
        resolved: null,
        ghost: null,
        selection: null,
        picked: [],
        error: null,
        proposal: null,
      });
      await get().refreshVariants();
      const first = get().variants[0];
      if (first) await get().selectVariant(first.id);
    },

    refreshVariants: async () => {
      const { projectId } = get();
      if (!projectId) return;
      try {
        set(await api.listVariants(projectId));
      } catch (e) {
        set({ error: message(e) });
      }
    },

    selectVariant: async (id) => {
      const { projectId } = get();
      if (!projectId) return;
      set({ proposal: null });
      get().preview(null);
      set({ variantId: id, selection: null, picked: [], busy: true });
      try {
        set({ resolved: await api.getResolved(projectId, id), error: null });
      } catch (e) {
        set({ error: message(e) });
      } finally {
        set({ busy: false });
      }
    },

    apply: async (ops) => {
      if (!confirmRemovals(get().resolved?.scene, ops)) return false;
      return run((p, v) => api.applyOps(p, v, ops));
    },

    preview: (ops) => {
      // While a prompt's answer is on show, "no edit" means its ghost, not none.
      const { proposal } = get();
      if (ops === null && proposal) ops = proposalOps(proposal);
      if (ops === null || ops.length === 0) {
        pending = null;
        generation++;
        if (get().ghost) set({ ghost: null });
        return;
      }
      pending = ops;
      if (!inflight) void drain();
    },

    undo: async () => {
      await run(api.undo);
    },
    redo: async () => {
      await run(api.redo);
    },
    setTool: (tool) => {
      get().preview(null);
      set({ tool });
    },
    setWallKind: (wallKind) => set({ wallKind }),
    setOpeningType: (openingType) => set({ openingType, tool: "opening" }),
    select: (selection) => set({ selection, picked: selection?.kind === "object" ? [selection.id] : [] }),
    togglePick: (id) => {
      const { picked, selection } = get();
      const base = selection?.kind === "object" && !picked.includes(selection.id) ? [selection.id] : picked;
      const next = base.includes(id) ? base.filter((x) => x !== id) : [...base, id];
      const last = next[next.length - 1];
      set({ picked: next, selection: last ? { kind: "object", id: last } : null });
    },
    setError: (error) => set({ error }),
    setRegion: (region) => set({ region }),
    propose: (proposal) => {
      set({ proposal });
      get().preview(null);
    },
    saveViews: async (views) => {
      const { projectId, variantId } = get();
      if (!projectId || !variantId) return;
      try {
        const v = await api.saveViews(projectId, variantId, views);
        set((s) => ({ variants: s.variants.map((x) => (x.id === v.id ? v : x)), error: null }));
      } catch (e) {
        set({ error: message(e) });
      }
    },
  };
});
