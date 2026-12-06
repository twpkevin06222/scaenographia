import { create } from "zustand";
import type { ResolvedScene, Wall } from "../types/scene";
import * as api from "./api";
import type { Op, VariantInfo } from "./schema";

export type Tool = "select" | "wall" | "opening" | "room" | "dimension" | "calibrate";
export type OpeningType = "door" | "sliding" | "pocket" | "window" | "archway";
export type Selection = {
  kind: "wall" | "opening" | "room" | "object" | "issue" | "dimension";
  id: string;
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
  setError: (error: string | null) => void;
};

const message = (e: unknown) => (e instanceof Error ? e.message : String(e));

let pending: Op[] | null = null;
let inflight = false;
let generation = 0; // bumped when the ghost is cleared, so a late preview response is dropped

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

    init: async (projectId) => {
      set({ projectId, variantId: null, resolved: null, ghost: null, selection: null, error: null });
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
      get().preview(null);
      set({ variantId: id, selection: null, busy: true });
      try {
        set({ resolved: await api.getResolved(projectId, id), error: null });
      } catch (e) {
        set({ error: message(e) });
      } finally {
        set({ busy: false });
      }
    },

    apply: (ops) => run((p, v) => api.applyOps(p, v, ops)),

    preview: (ops) => {
      if (ops === null) {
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
    select: (selection) => set({ selection }),
    setError: (error) => set({ error }),
  };
});
