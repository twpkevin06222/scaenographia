/** zod schemas for what the design editor loads. Each one `satisfies` the type generated from the
 * pydantic models, so a schema change that is not mirrored here fails `tsc`. */
import { z } from "zod";
import type {
  DerivedRoom,
  Issue,
  Opening,
  OpeningGeometry,
  ResolvedScene,
  Room,
  SavedView,
  Scene,
  SceneObject,
  Shape,
  Variant,
  Wall,
  WallGeometry,
} from "../types/scene.ts";

const point = z.tuple([z.number(), z.number()]);
const ring = z.array(point);
const shape = z.object({ exterior: ring, holes: z.array(ring) }) satisfies z.ZodType<Shape>;

export const ROOM_TYPES = [
  "living",
  "dining",
  "kitchen",
  "bedroom",
  "bathroom",
  "toilet",
  "study",
  "entry",
  "corridor",
  "laundry",
  "balcony",
  "storage",
  "other",
] as const satisfies readonly Room["type"][];
export const WALL_KINDS = [
  "exterior",
  "structural",
  "partition",
  "half_wall",
  "glass",
] as const satisfies readonly Wall["kind"][];
export const OPENING_TYPES = [
  "door",
  "sliding",
  "pocket",
  "window",
  "archway",
] as const satisfies readonly Opening["type"][];

const wall = z.object({
  id: z.string(),
  a: point,
  b: point,
  thickness: z.number(),
  height: z.number(),
  kind: z.enum(WALL_KINDS),
}) satisfies z.ZodType<Wall>;

const opening = z.object({
  id: z.string(),
  wall_id: z.string(),
  type: z.enum(OPENING_TYPES),
  offset: z.number(),
  width: z.number(),
  height: z.number(),
  sill: z.number(),
  hinge_side: z.enum(["left", "right"]),
  opens: z.enum(["in", "out"]),
}) satisfies z.ZodType<Opening>;

const room = z.object({
  id: z.string(),
  label: z.string(),
  type: z.enum(ROOM_TYPES),
  seed: point,
}) satisfies z.ZodType<Room>;

const sceneObject = z.object({
  id: z.string(),
  category: z.string(),
  asset_id: z.string().nullable(),
  anchor: z.discriminatedUnion("kind", [
    z.object({
      kind: z.literal("wall"),
      room_id: z.string(),
      wall_id: z.string(),
      side: z.enum(["left", "right"]),
      offset_m: z.number(),
      distance_from_wall_m: z.number(),
      yaw_rel: z.number(),
    }),
    z.object({ kind: z.literal("room"), room_id: z.string(), u: z.number(), v: z.number(), yaw: z.number() }),
  ]),
  dims: z.object({ w: z.number(), d: z.number(), h: z.number() }),
  source: z.enum(["plan", "prompt", "reference", "solver"]),
}) satisfies z.ZodType<SceneObject>;

const withId = z.object({ id: z.string() });

export const sceneSchema = z.object({
  units: z.literal("m"),
  north_deg: z.number(),
  walls: z.array(wall),
  openings: z.array(opening),
  rooms: z.array(room),
  objects: z.array(sceneObject),
  annotations: z.array(
    z.object({ id: z.string(), position: point, text: z.string(), status: z.enum(["open", "resolved"]) }),
  ),
  materials: z.array(withId),
  styles: z.array(withId),
  lights: z.array(withId),
  version: z.number(),
}) satisfies z.ZodType<Scene>;

const derivedRoom = room.extend({
  polygon: shape.nullable(),
  area: z.number(),
  wall_ids: z.array(z.string()),
  auto: z.boolean(),
}) satisfies z.ZodType<DerivedRoom>;

const wallGeometry = z.object({
  wall_id: z.string(),
  footprint: shape,
  outline: z.array(shape),
}) satisfies z.ZodType<WallGeometry>;

const openingGeometry = z.object({
  opening_id: z.string(),
  wall_id: z.string(),
  a: point,
  b: point,
  swing: z.object({ hinge: point, radius: z.number(), start_deg: z.number(), end_deg: z.number() }).nullable(),
}) satisfies z.ZodType<OpeningGeometry>;

const issue = z.object({
  code: z.enum([
    "door_swing_blocked",
    "walkway_narrow",
    "object_overlaps_wall",
    "object_overlap",
    "object_outside_room",
    "window_blocked",
    "structural_wall_edited",
    "structural_wall_removed",
    "room_seed_outside",
    "room_seed_shared",
    "anchor_wall_missing",
    "anchor_room_missing",
    "anchor_off_wall",
    "opening_off_wall",
  ]),
  severity: z.enum(["warning", "error"]),
  message: z.string(),
  ids: z.array(z.string()),
  at: point.nullable(),
}) satisfies z.ZodType<Issue>;

export const resolvedSchema = z.object({
  scene: sceneSchema,
  rooms: z.array(derivedRoom),
  poses: z.record(z.string(), z.object({ x: z.number(), y: z.number(), yaw: z.number() })),
  walls: z.array(wallGeometry),
  plan_outline: z.array(shape),
  openings: z.array(openingGeometry),
  meshes: z.array(z.object({ wall_id: z.string(), key: z.string() })),
  warnings: z.array(issue),
}) satisfies z.ZodType<ResolvedScene>;

/** A variant as the editor lists it; its ops are only counted, so they are not parsed. */
const point3 = z.tuple([z.number(), z.number(), z.number()]);
export const savedViewSchema = z.object({
  name: z.string(),
  eye: point3,
  target: point3,
  fov_deg: z.number(),
}) satisfies z.ZodType<SavedView>;

export const variantSchema = z.object({
  id: z.string(),
  name: z.string(),
  base_version: z.number(),
  views: z.array(savedViewSchema),
  ops: z.array(z.unknown()),
});
export type VariantInfo = z.infer<typeof variantSchema>;
export type Op = Variant["ops"][number];

/** An op the server built for a prompt. Only its tag is checked here: the server validates the
 * whole op again when it is previewed or applied. */
const opSchema = z.custom<Op>((v) => typeof v === "object" && v !== null && "op" in v && typeof v.op === "string");

export const REGION_KINDS = ["box", "lasso", "line", "point"] as const;
export const regionSchema = z.object({ kind: z.enum(REGION_KINDS), points: z.array(point) });
export type Region = z.infer<typeof regionSchema>;

export const regionPlanSchema = z.object({
  region: regionSchema,
  calls: z.array(
    z.object({
      tool: z.string(),
      args: z.record(z.string(), z.unknown()),
      error: z.string().nullable(),
      candidates: z.array(z.object({ label: z.string(), ops: z.array(opSchema), confirm: z.string().nullable() })),
    }),
  ),
});
export type RegionPlan = z.infer<typeof regionPlanSchema>;
