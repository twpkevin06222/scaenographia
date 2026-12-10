/** Op builders: the only way the editor changes a scene. */
import type { Opening, RoomAnchor, UpdateOpening, Wall, WallAnchor } from "../types/scene";
import { newId, type Vec2 } from "./plan";
import type { Op } from "./schema";
import type { OpeningType } from "./store";

export const WALL_DEFAULTS: Record<Wall["kind"], { thickness: number; height: number }> = {
  exterior: { thickness: 0.25, height: 2.7 },
  structural: { thickness: 0.2, height: 2.7 },
  partition: { thickness: 0.1, height: 2.7 },
  half_wall: { thickness: 0.1, height: 1.1 },
  glass: { thickness: 0.05, height: 2.7 },
  boundary: { thickness: 0.02, height: 2.7 }, // not built: splits rooms only
};

export const OPENING_DEFAULTS: Record<OpeningType, { width: number; height: number; sill: number }> = {
  door: { width: 0.9, height: 2.1, sill: 0 },
  sliding: { width: 1.8, height: 2.1, sill: 0 },
  pocket: { width: 0.8, height: 2.1, sill: 0 },
  window: { width: 1.2, height: 1.2, sill: 0.9 },
  archway: { width: 1.2, height: 2.1, sill: 0 },
};

export const addWall = (a: Vec2, b: Vec2, kind: Wall["kind"]): Op => ({
  op: "add_wall",
  wall: { id: newId("w"), a, b, kind, ...WALL_DEFAULTS[kind] },
});

export const moveWall = (wall_id: string, a: Vec2 | null, b: Vec2 | null): Op => ({ op: "move_wall", wall_id, a, b });

export function addOpening(wall: Wall, offset: number, type: OpeningType, id = newId("o")): Op {
  const d = OPENING_DEFAULTS[type];
  // Never taller than the wall it goes in (half walls), so the op is valid.
  const height = Math.min(d.height, wall.height - d.sill);
  const opening: Opening = { id, wall_id: wall.id, type, offset, ...d, height, hinge_side: "left", opens: "in" };
  return { op: "add_opening", opening };
}

const NO_CHANGE: Omit<UpdateOpening, "op" | "opening_id"> = {
  wall_id: null,
  type: null,
  offset: null,
  width: null,
  height: null,
  sill: null,
  hinge_side: null,
  opens: null,
};

export const updateOpening = (opening_id: string, change: Partial<typeof NO_CHANGE>): Op => ({
  op: "update_opening",
  opening_id,
  ...NO_CHANGE,
  ...change,
});

const LIGHT_UNCHANGED: Omit<Extract<Op, { op: "update_light" }>, "op" | "light_id"> = {
  kind: null,
  anchor: null,
  height_m: null,
  colour_temp_k: null,
  lumens: null,
  beam_deg: null,
  length_m: null,
  fixture_asset_id: null,
};

/** Change some of a light's fields; the rest stay. */
export const updateLight = (light_id: string, change: Partial<typeof LIGHT_UNCHANGED>): Op => ({
  op: "update_light",
  light_id,
  ...LIGHT_UNCHANGED,
  ...change,
});

const BUILTIN_UNCHANGED: Omit<Extract<Op, { op: "update_builtin" }>, "op" | "run_id"> = {
  family: null,
  wall_id: null,
  side: null,
  start_m: null,
  length_m: null,
  modules: null,
  upper: null,
};

/** Change some of a built-in run's fields; a new length or family lays its modules out again. */
export const updateBuiltIn = (run_id: string, change: Partial<typeof BUILTIN_UNCHANGED>): Op => ({
  op: "update_builtin",
  run_id,
  ...BUILTIN_UNCHANGED,
  ...change,
});

export const moveObject = (object_id: string, anchor: WallAnchor | RoomAnchor): Op => ({
  op: "move_object",
  object_id,
  anchor,
});

/** Remove whatever is selected; rooms are seeds of the walls around them and are not removed. */
export function removeOp(kind: string, id: string): Op | null {
  if (kind === "wall") return { op: "remove_wall", wall_id: id };
  if (kind === "opening") return { op: "remove_opening", opening_id: id };
  if (kind === "object") return { op: "remove_object", object_id: id };
  if (kind === "light") return { op: "remove_light", light_id: id };
  if (kind === "builtin") return { op: "remove_builtin", run_id: id };
  if (kind === "dimension") return { op: "remove_dimension", dimension_id: id };
  return null;
}
