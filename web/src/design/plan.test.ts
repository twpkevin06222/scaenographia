// Run with: pnpm test (node --test, native TypeScript)
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import type { Wall } from "../types/scene.ts";
import {
  dimension,
  editRegion,
  legibleDimensions,
  regionHandles,
  shapePath,
  snapOpening,
  snapPoint,
  swingPaths,
} from "./plan.ts";
import { resolvedSchema } from "./schema.ts";

const wall = (id: string, a: [number, number], b: [number, number]): Wall => ({
  id,
  a,
  b,
  thickness: 0.1,
  height: 2.7,
  kind: "partition",
});

test("the resolved fixture the API produces parses with the zod schema", () => {
  const raw: unknown = JSON.parse(
    readFileSync(new URL("../../../tests/fixtures/simple_apartment.resolved.json", import.meta.url), "utf8"),
  );
  const r = resolvedSchema.parse(raw);
  assert.equal(r.rooms.length, 6);
  assert.equal(r.openings.filter((o) => o.swing).length, 5);
  assert.throws(() => resolvedSchema.parse({ ...(raw as object), warnings: [{ code: "made_up" }] }));
});

test("wall drawing snaps to ends, then onto walls, then to angles and the grid", () => {
  const walls = [wall("a", [0, 0], [4, 0])];
  assert.deepEqual(snapPoint([3.97, 0.02], walls, 0.1), { p: [4, 0], kind: "end" });
  assert.deepEqual(snapPoint([2.03, 0.04], walls, 0.1), { p: [2.03, 0], kind: "wall" });
  const angled = snapPoint([2, 2.1], [], 0.1, [0, 0]);
  assert.equal(angled.kind, "angle");
  assert.ok(Math.abs(angled.p[0] - angled.p[1]) < 1e-9); // 45 degrees
  assert.deepEqual(snapPoint([1.234, 0.987], [], 0.1), { p: [1.25, 1], kind: "grid" });
});

test("openings centre on the pointer and stay inside the wall", () => {
  const walls = [wall("a", [0, 0], [4, 0]), wall("b", [4, 0], [4, 3])];
  assert.deepEqual(snapOpening([2, 0.05], walls, 0.2, 1), { wall: walls[0], offset: 1.5 });
  assert.equal(snapOpening([3.9, 0.05], walls, 0.2, 1)?.offset, 3); // clamped at the end
  assert.equal(snapOpening([2, 1], walls, 0.2, 1), null);
});

test("paths and labels", () => {
  assert.equal(
    shapePath({
      exterior: [
        [0, 0],
        [1, 0],
        [1, 1],
      ],
      holes: [],
    }),
    "M0 0L1 0L1 1Z",
  );
  // Hinge at the origin, closed along +x to (1, 0), open along +y.
  const { arc, leaf } = swingPaths({ hinge: [0, 0], radius: 1, start_deg: 0, end_deg: 90 }, [1, 0]);
  assert.equal(arc, "M1 0A1 1 0 0 1 0 1");
  assert.deepEqual(
    leaf.map((p) => p.map((v) => +v.toFixed(9))),
    [
      [0, 0],
      [0, 1],
    ],
  );
  const d = dimension([0, 0], [0, -3], 0.5); // runs "up" the screen: text stays upright
  assert.equal(d.text, "3.00 m");
  assert.equal(d.angle, 90);
});

test("short wall pieces drop their dimensions until zoomed in; labels never overlap", () => {
  // A 4 m wall, and beside it a chain of 10 cm pieces like a vectorized draft's.
  const long = { a: [0, 0] as [number, number], b: [4, 0] as [number, number], offset: 0.2 };
  const pieces = Array.from({ length: 10 }, (_, i) => ({
    a: [i * 0.1, 1] as [number, number],
    b: [(i + 1) * 0.1, 1] as [number, number],
    offset: 0.2,
  }));
  const texts = (px: number) => legibleDimensions([...pieces, long], px).map((d) => d.text);
  assert.deepEqual(texts(0.02), ["4.00 m"]); // 2 cm a pixel: a 10 cm piece can't hold "0.10 m"
  const close = legibleDimensions([...pieces, long], 0.001); // 1 mm a pixel
  assert.equal(close.length, 11);
  // Two walls on the same line: the shorter one's label would sit on the longer one's.
  const twin = legibleDimensions([long, { ...long, b: [3.9, 0] }], 0.02);
  assert.deepEqual(
    twin.map((d) => d.text),
    ["4.00 m"],
  );
  // Dimensions drawn by hand always show.
  const mine = legibleDimensions([{ ...pieces[0]!, always: true }], 0.02);
  assert.equal(mine.length, 1);
});

test("a drawn region moves whole, and a box resizes from any corner", () => {
  const box = {
    kind: "box" as const,
    points: [
      [0, 0],
      [2, 1],
    ] as [number, number][],
  };
  assert.deepEqual(regionHandles(box), [
    [0, 0],
    [2, 0],
    [2, 1],
    [0, 1],
  ]);
  assert.deepEqual(editRegion(box, null, [1, 1], [1.5, 0]).points, [
    [0.5, -1],
    [2.5, 0],
  ]);
  // dragging the top-right corner keeps the bottom-left one where it is
  assert.deepEqual(editRegion(box, 1, [2, 0], [3, -1]).points, [
    [0, 1],
    [3, -1],
  ]);
  const line = {
    kind: "line" as const,
    points: [
      [0, 0],
      [1, 0],
      [2, 0],
    ] as [number, number][],
  };
  assert.deepEqual(editRegion(line, 1, [1, 0], [1, 1]).points, [
    [0, 0],
    [1, 1],
    [2, 0],
  ]);
  assert.deepEqual(
    regionHandles({
      kind: "lasso",
      points: [
        [0, 0],
        [1, 0],
        [1, 1],
      ],
    }),
    [],
  );
});
