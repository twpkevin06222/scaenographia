/** zod schemas for what the design editor loads. Each one `satisfies` the type generated from the
 * pydantic models, so a schema change that is not mirrored here fails `tsc`. */
import { z } from "zod";
import type {
  BuiltInRun,
  DerivedRoom,
  Issue,
  Light,
  Material,
  Opening,
  OpeningGeometry,
  ResolvedBuiltIn,
  ResolvedLight,
  ResolvedScene,
  ResolvedSurface,
  RoleSpec,
  Room,
  SavedView,
  Scene,
  SceneObject,
  Shape,
  Site,
  Style,
  StyleSpec,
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
  "boundary",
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
  style_id: z.string().nullable(),
}) satisfies z.ZodType<Room>;

export const ROLES = [
  "floor",
  "walls",
  "ceiling",
  "accent_wall",
  "wet_wall",
  "skirting",
  "door_frame",
  "builtin_front",
  "builtin_top",
  "hardware",
  "sanitaryware",
  "textile",
] as const;
export const MATERIAL_KINDS = [
  "wood",
  "tile",
  "stone",
  "concrete",
  "plaster",
  "paint",
  "fabric",
  "leather",
  "metal",
  "ceramic",
  "glass",
] as const;
export const FINISHES = ["matte", "satin", "gloss", "textured"] as const;

const nullableString = z.string().nullable();
export const materialSchema = z.object({
  id: z.string(),
  name: z.string(),
  kind: z.enum(["pbr", "color", "baked"]),
  base_color: z.string(),
  maps: z.object({
    base_color: nullableString,
    normal: nullableString,
    roughness: nullableString,
    metalness: nullableString,
    ao: nullableString,
  }),
  roughness: z.number(),
  metalness: z.number(),
  uv_scale_m: z.number(),
  tags: z.array(z.string()),
  licence: z.string(),
  source: z.string(),
  uv_rect: z.tuple([z.number(), z.number(), z.number(), z.number()]).nullable(),
  provenance: z
    .object({
      surface: z.string(),
      fallback_material_id: nullableString,
      sources: z.array(
        z.object({ render_id: z.string(), output_id: z.string(), image: z.string(), share: z.number() }),
      ),
      coverage: z.number(),
      texels_per_m: z.number(),
      created: z.string(),
    })
    .nullable(),
}) satisfies z.ZodType<Material>;

const roleSpec = z.object({
  role: z.enum(ROLES),
  kind: z.enum(MATERIAL_KINDS),
  colour: z.string(),
  finish: z.enum(FINISHES),
  pattern: nullableString,
}) satisfies z.ZodType<RoleSpec>;

export const styleSpecSchema = z.object({
  name: z.string(),
  palette: z.array(z.string()),
  roles: z.array(roleSpec),
  furniture: z.array(z.string()),
  mood: z.array(z.string()),
  lighting: z.array(z.string()),
}) satisfies z.ZodType<StyleSpec>;

export const styleSchema = z.object({
  id: z.string(),
  name: z.string(),
  roles: z.record(z.string(), z.string()),
  palette: z.array(z.string()),
  tags: z.array(z.string()),
  spec: styleSpecSchema.nullable(),
}) satisfies z.ZodType<Style>;

export const mappedStyleSchema = z.object({
  style: styleSchema,
  new_materials: z.array(materialSchema),
  choices: z.array(z.object({ role: z.string(), material_id: z.string(), delta_e: z.number(), exact: z.boolean() })),
});
export type MappedStyle = z.infer<typeof mappedStyleSchema>;

const surfaceSchema = z.object({
  role: z.enum(ROLES).nullable(),
  room_id: nullableString,
  material_id: nullableString,
  source: z.enum(["override", "surface_style", "room", "house", "default", "none"]),
}) satisfies z.ZodType<ResolvedSurface>;

const anchor = z.discriminatedUnion("kind", [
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
]);

export const LIGHT_KINDS = ["pendant", "downlight", "wall", "floor_lamp", "table_lamp", "strip"] as const;
const light = z.object({
  id: z.string(),
  kind: z.enum(LIGHT_KINDS),
  anchor,
  height_m: z.number().nullable(),
  colour_temp_k: z.number(),
  lumens: z.number(),
  beam_deg: z.number(),
  length_m: z.number(),
  fixture_asset_id: z.string().nullable(),
}) satisfies z.ZodType<Light>;

const site = z.object({ latitude: z.number(), longitude: z.number(), timezone: z.string() }) satisfies z.ZodType<Site>;

const resolvedLight = z.object({
  kind: z.enum(LIGHT_KINDS),
  room_id: z.string(),
  x: z.number(),
  y: z.number(),
  z: z.number(),
  yaw: z.number(),
  colour: z.string(),
  lumens: z.number(),
  beam_deg: z.number(),
  length_m: z.number(),
}) satisfies z.ZodType<ResolvedLight>;

export const BUILTIN_FAMILIES = ["kitchen", "wardrobe", "vanity", "shelving", "tv_unit", "window_seat"] as const;

const builtin = z.object({
  id: z.string(),
  family: z.enum(BUILTIN_FAMILIES),
  room_id: z.string(),
  wall_id: z.string(),
  side: z.enum(["left", "right"]),
  start_m: z.number(),
  length_m: z.number(),
  modules: z.array(z.object({ kind: z.string(), width: z.number() })),
  upper: z.boolean(),
}) satisfies z.ZodType<BuiltInRun>;

const resolvedBuiltIn = z.object({
  family: z.string(),
  room_id: z.string(),
  modules: z.array(
    z.object({
      kind: z.string(),
      x: z.number(),
      y: z.number(),
      yaw: z.number(),
      w: z.number(),
      d: z.number(),
      h: z.number(),
      z: z.number(),
      symbol: z.array(z.array(point)),
    }),
  ),
}) satisfies z.ZodType<ResolvedBuiltIn>;

const sceneObject = z.object({
  id: z.string(),
  category: z.string(),
  asset_id: z.string().nullable(),
  anchor,
  dims: z.object({ w: z.number(), d: z.number(), h: z.number() }),
  source: z.enum(["plan", "prompt", "reference", "solver"]),
}) satisfies z.ZodType<SceneObject>;

export const sceneSchema = z.object({
  units: z.literal("m"),
  north_deg: z.number(),
  walls: z.array(wall),
  openings: z.array(opening),
  rooms: z.array(room),
  objects: z.array(sceneObject),
  annotations: z.array(
    z.object({
      id: z.string(),
      position: point,
      text: z.string(),
      status: z.enum(["open", "resolved"]),
      object_id: nullableString,
    }),
  ),
  dimensions: z.array(z.object({ id: z.string(), a: point, b: point })),
  materials: z.array(materialSchema),
  styles: z.array(styleSchema),
  house_style: nullableString,
  surface_materials: z.record(z.string(), z.string()),
  surface_styles: z.record(z.string(), z.string()),
  surface_roles: z.record(z.string(), z.enum(ROLES)),
  builtins: z.array(builtin),
  lights: z.array(light),
  site: site.nullable(),
  version: z.number(),
}) satisfies z.ZodType<Scene>;

const derivedRoom = room.omit({ style_id: true }).extend({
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
    "material_missing",
    "style_missing",
    "light_above_ceiling",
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
  surfaces: z.record(z.string(), surfaceSchema),
  materials: z.record(z.string(), materialSchema),
  builtins: z.record(z.string(), resolvedBuiltIn),
  lights: z.record(z.string(), resolvedLight),
}) satisfies z.ZodType<ResolvedScene>;

/** The sun over a day at the scene's site (GET .../daylight). */
export const daylightSchema = z.object({
  site,
  date: z.string(),
  path: z.array(
    z.object({
      minute: z.number(),
      azimuth: z.number(),
      elevation: z.number(),
      direction: z.tuple([z.number(), z.number(), z.number()]),
    }),
  ),
  presets: z.record(z.string(), z.number().nullable()),
});
export type Daylight = z.infer<typeof daylightSchema>;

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

/** A tidy_walls op from the server; it is validated in full when applied. */
type TidyOp = Extract<Op, { op: "tidy_walls" }>;
export const tidiedSchema = z.object({
  op: z.custom<TidyOp>((v) => typeof v === "object" && v !== null && "op" in v && v.op === "tidy_walls").nullable(),
  unresolved: z.array(z.object({ wall_id: z.string(), at: point, gap: z.number() })),
});
export type Unresolved = z.infer<typeof tidiedSchema>["unresolved"][number];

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
