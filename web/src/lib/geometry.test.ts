// Run with: pnpm test (node --test, native TypeScript; no test framework needed)
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import type { Scene, Wall } from "../types/legacy_scene.ts";
import { mirror, normalize, rescale, snapOpening, snapToEndpoint, wallElevation } from "./geometry.ts";

const fixture = JSON.parse(
  readFileSync(new URL("../../../tests/fixtures/legacy_apartment.json", import.meta.url), "utf8"),
) as Scene;
const wall = (id: string, a: [number, number], b: [number, number]): Wall => ({
  id,
  a,
  b,
  thickness: 0.2,
  height: 2.7,
});

test("door is a notch in the outline, window is a hole", () => {
  const w = wall("w", [0, 0], [5, 0]);
  const { outline, holes } = wallElevation(w, [
    { id: "win", wall_id: "w", type: "window", offset: 3, width: 1, height: 1.2, sill: 0.9 },
    { id: "d", wall_id: "w", type: "door", offset: 1, width: 0.9, height: 2.1, sill: 0 },
  ]);
  assert.deepEqual(outline, [
    [0, 0], [1, 0], [1, 2.1], [1.9, 2.1], [1.9, 0], [5, 0], [5, 2.7], [0, 2.7],
  ]); // prettier-ignore
  assert.deepEqual(holes, [[[3, 0.9], [4, 0.9], [4, 2.1], [3, 2.1]]]); // prettier-ignore
});

test("door flush with the wall start does not repeat the corner", () => {
  const w = wall("w", [0, 0], [2, 0]);
  const { outline } = wallElevation(w, [
    { id: "d", wall_id: "w", type: "door", offset: 0, width: 0.9, height: 2.7, sill: 0 },
  ]);
  assert.deepEqual(outline[0]!, [0, 0]);
  assert.notDeepEqual(outline[1]!, [0, 0]);
  assert.ok(Math.abs(outline[1]![1] - 2.699) < 1e-9); // full-height door kept 1 mm below the top
});

test("openings snap to the nearest wall and stay inside it", () => {
  const walls = [wall("a", [0, 0], [5, 0]), wall("b", [5, 0], [5, 4])];
  assert.deepEqual(snapOpening([2, 0.1], walls, 0.3, 1), { wall: walls[0]!, offset: 1.5 });
  assert.equal(snapOpening([4.9, 0.05], walls, 0.3, 1)?.offset, 4); // clamped to the wall end
  assert.equal(snapOpening([2, 1], walls, 0.3, 1), null); // too far from any wall
  assert.deepEqual(snapToEndpoint([4.95, 0.04], walls, 0.15), [5, 0]);
});

test("normalize clamps or drops openings that no longer fit", () => {
  const s = structuredClone(fixture);
  s.walls[0]!.b = [2, 0]; // w1 shrinks from 5 m to 2 m; win1 (offset 1.5, width 1.5) must move
  s.walls[6]!.b = [5, 0.5]; // w7 shrinks to 0.5 m; door d2 (0.8 m) cannot fit
  const n = normalize(s);
  assert.equal(n.openings.find((o) => o.id === "win1")?.offset, 0.5);
  assert.equal(
    n.openings.find((o) => o.id === "d2"),
    undefined,
  );
});

test("rescale scales traced geometry, not physical sizes", () => {
  const s = rescale(fixture, 2);
  assert.deepEqual(s.walls[0]!.b, [10, 0]);
  assert.equal(s.walls[0]!.thickness, 0.2);
  assert.deepEqual(s.rooms[1]!.polygon[1], [16, 0]);
  const win1 = s.openings.find((o) => o.id === "win1")!;
  assert.equal(win1.width, 1.5);
  assert.equal(win1.offset + win1.width / 2, (1.5 + 0.75) * 2); // centre moves with the wall
  assert.deepEqual(s.objects[0]!.pos, [5, 6.8, 0]); // position scales, height does not
  assert.deepEqual(s.objects[0]!.bbox, fixture.objects[0]!.bbox);
  assert.deepEqual(s.capture!.trajectory[1]!, [5, 4, 1.5]); // time unchanged
  assert.deepEqual(s.capture!.T_video_to_plan, [
    [0, -2, 0, 2],
    [2, 0, 0, 4],
    [0, 0, 1, 0],
    [0, 0, 0, 1],
  ]);
});

test("mirror flips the plan about x = axis and drops the stale registration", () => {
  const scene = {
    ...fixture,
    objects: [...fixture.objects, { ...fixture.objects[0]!, id: "v", source: "video" as const }],
  };
  const m = mirror(scene, 3);
  assert.deepEqual(m.walls[0]!.a, [6 - fixture.walls[0]!.a[0], fixture.walls[0]!.a[1]]);
  assert.deepEqual(m.walls[0]!.b, [6 - fixture.walls[0]!.b[0], fixture.walls[0]!.b[1]]);
  assert.deepEqual(m.openings, fixture.openings); // offsets are measured from wall.a, which stays a
  assert.equal(m.capture, null);
  const kept = fixture.objects.filter((o) => o.source !== "video");
  assert.ok(kept.length > 0 && kept.length < fixture.objects.length);
  assert.deepEqual(
    m.objects.map((o) => o.id),
    kept.map((o) => o.id),
  );
  const o = kept[0]!;
  assert.deepEqual(m.objects[0]!.pos, [6 - o.pos[0], o.pos[1], o.pos[2]]);
  assert.equal(m.objects[0]!.yaw_deg, (360 - o.yaw_deg) % 360);
  assert.deepEqual(mirror(mirror(fixture, 3), 3).walls, fixture.walls); // its own inverse
});
