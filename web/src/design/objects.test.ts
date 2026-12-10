// Run with: pnpm test (node --test, native TypeScript)
import assert from "node:assert/strict";
import { test } from "node:test";
import type { ResolvedScene } from "../types/scene.ts";
import { parseLengthAngle, transformObjects, wallAngle, wallEnd } from "./plan.ts";

// A 10 x 10 room with a table at (4, 5) and a chair at (6, 5).
const obj = (id: string, u: number) => ({ id, anchor: { kind: "room", room_id: "r1", u, v: 0.5, yaw: 0 } });
const scene = {
  scene: { objects: [obj("table", 0.4), obj("chair", 0.6)], walls: [] },
  rooms: [
    {
      id: "r1",
      polygon: {
        exterior: [
          [0, 0],
          [10, 0],
          [10, 10],
          [0, 10],
        ],
      },
    },
  ],
  poses: { table: { x: 4, y: 5, yaw: 0 }, chair: { x: 6, y: 5, yaw: 0 } },
} as unknown as ResolvedScene;

const anchors = (ops: ReturnType<typeof transformObjects>) =>
  ops.map((op) =>
    op.op === "move_object" && op.anchor.kind === "room" ? [op.anchor.u, op.anchor.v, op.anchor.yaw] : null,
  );

test("a group moves by the drag offset", () => {
  assert.deepEqual(anchors(transformObjects(scene, ["table", "chair"], [1, 0])), [
    [0.5, 0.5, 0],
    [0.7, 0.5, 0],
  ]);
});

test("a group turns about its joint centre and each piece turns with it", () => {
  assert.deepEqual(anchors(transformObjects(scene, ["table", "chair"], [0, 0], 90)), [
    [0.5, 0.4, 90],
    [0.5, 0.6, 90],
  ]);
});

test("wall angle reads counter-clockwise on screen", () => {
  assert.equal(wallAngle([0, 0], [1, 0]), 0);
  assert.equal(wallAngle([0, 0], [0, -1]), 90); // up the screen
  assert.equal(wallAngle([0, 0], [-1, 1]), 225);
});

test("a typed length and angle give the wall end wallAngle reads back", () => {
  const b = wallEnd([1, 1], 2, 90);
  assert.deepEqual(b, [1, -1]);
  assert.equal(wallAngle([1, 1], wallEnd([1, 1], 3, 30)), 30);
  assert.deepEqual(parseLengthAngle("3.5, 45", 0), { length: 3.5, angle: 45 });
  assert.deepEqual(parseLengthAngle("2", 90), { length: 2, angle: 90 });
  assert.equal(parseLengthAngle("-1", 0), null);
  assert.equal(parseLengthAngle("abc", 0), null);
});
