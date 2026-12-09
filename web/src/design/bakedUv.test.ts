// Run with: pnpm test (node --test, native TypeScript)
import assert from "node:assert/strict";
import { test } from "node:test";
import * as THREE from "three";
import { frontUvBox, placeBaked, type UvRect } from "./bakedUv.ts";

// Geometry attributes are float32.
const near = (a: number, b: number, what: string) => assert.ok(Math.abs(a - b) < 1e-6, `${what}: ${a} != ${b}`);

test("a baked texture covers its UV rectangle once, clamped", () => {
  const t = new THREE.Texture();
  const rect: UvRect = [0.1, 0.2, 3.9, 2.6];
  placeBaked(t, rect);
  t.updateMatrix(); // what three's shaders apply to the mesh UVs
  for (const [u, v] of [
    [0.1, 0.2],
    [3.9, 2.6],
    [2.0, 1.3],
  ] as const) {
    const p = new THREE.Vector2(u, v).applyMatrix3(t.matrix);
    near(p.x, (u - 0.1) / 3.8, "s");
    near(p.y, (v - 0.2) / 2.4, "t"); // t = 0 is the bottom row (flipY): the bake's v0
  }
  assert.equal(t.wrapS, THREE.ClampToEdgeWrapping);
  assert.equal(t.wrapT, THREE.ClampToEdgeWrapping);
});

test("a module's front UVs are the run's metres, as render/bake.planes has them", () => {
  const m = { x: 1.3, y: 0.45, yaw: 30, z: 0.0, w: 0.6, d: 0.58 };
  const body = 0.87;
  const g = frontUvBox(m, body);
  const yaw = THREE.MathUtils.degToRad(m.yaw);
  const [c, s] = [Math.cos(yaw), Math.sin(yaw)];
  // The 3D view's placement: the group at world(x, y, z) turned by -yaw about y, the box raised
  // by body / 2. Plan (x, y) is world (x, z).
  const group = new THREE.Object3D();
  group.position.set(m.x, m.z, m.y);
  group.rotation.set(0, -yaw, 0);
  group.updateMatrixWorld();
  const pos = g.getAttribute("position");
  const uv = g.getAttribute("uv");
  const front = g.groups[4];
  assert.ok(front && g.index);
  for (let i = front.start; i < front.start + front.count; i++) {
    const v = g.index.getX(i);
    const p = new THREE.Vector3(pos.getX(v), pos.getY(v) + body / 2, pos.getZ(v)).applyMatrix4(group.matrixWorld);
    const [px, py] = [p.x, p.z];
    near((px - m.x) * -s + (py - m.y) * c, m.d / 2, "on the front plane"); // front faces (-s, c)
    near(uv.getX(v), px * c + py * s, "u along the run");
    near(uv.getY(v), p.y, "v is the height");
  }
});
