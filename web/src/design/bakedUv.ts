/** UVs for textures baked from renders (render/bake.py), kept free of the DOM so they can be tested
 * against three.js directly. */
import * as THREE from "three";

export type UvRect = [number, number, number, number];

/** Repeat and offset that put a baked texture over its UV rectangle (metres) once. Textures load
 * with flipY, so v0 meets the image's bottom row: the bake writes v1 as row 0. */
export function placeBaked(t: THREE.Texture, [u0, v0, u1, v1]: UvRect): void {
  t.wrapS = t.wrapT = THREE.ClampToEdgeWrapping;
  t.repeat.set(1 / (u1 - u0), 1 / (v1 - v0));
  t.offset.set(-u0 / (u1 - u0), -v0 / (v1 - v0));
}

/** A built-in module's box (w x body x d, centred) with its front face (+z, BoxGeometry group 4)
 * given UVs in the run's metres: along the run (plan direction of the module's yaw, from the plan
 * origin) and height above the floor, as render/bake.planes bakes a run front. */
export function frontUvBox(
  m: { x: number; y: number; yaw: number; z: number; w: number; d: number },
  body: number,
): THREE.BoxGeometry {
  const g = new THREE.BoxGeometry(m.w, body, m.d);
  const front = g.groups[4];
  if (!front || !g.index) return g;
  const yaw = THREE.MathUtils.degToRad(m.yaw);
  const along = m.x * Math.cos(yaw) + m.y * Math.sin(yaw); // the module centre along the run
  const pos = g.getAttribute("position");
  const uv = g.getAttribute("uv");
  for (let i = front.start; i < front.start + front.count; i++) {
    const v = g.index.getX(i);
    uv.setXY(v, along + pos.getX(v), m.z + body / 2 + pos.getY(v));
  }
  uv.needsUpdate = true;
  return g;
}
