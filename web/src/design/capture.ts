/** "Render this view": control passes of the 3D view at a model-friendly size. The server
 * (render/passes.py) turns depth into a 16-bit PNG, derives edges and fills in the legend.
 *
 * - beauty: the view as shown (tone mapped, sRGB), drawn on the canvas resized for a moment;
 *   three.js only tone maps when drawing to the screen.
 * - normals: view-space normals packed to RGB, drawn without antialiasing.
 * - ids: surface id per pixel as uint16 (0 = nothing), drawn as R + 256 G without antialiasing
 *   and sent raw: a canvas-encoded PNG can be colour-managed, which shifts the codes.
 * - depth: linear view depth in metres as float32 (0 = background).
 * Every pass is read top row first. Meshes carry their surface key in userData.surface (on the
 * mesh or a parent group); anything without one (lamps, helpers) gets id 0. */
import * as THREE from "three";
import { renderSize, type LongSide } from "./renderSize";

export type Passes = {
  width: number;
  height: number;
  beauty: Blob;
  normals: Blob;
  ids: Blob;
  depth: Blob;
  legend: Record<number, string>;
};

function surfaceOf(o: THREE.Object3D): string | null {
  for (let x: THREE.Object3D | null = o; x; x = x.parent) {
    const s: unknown = x.userData["surface"];
    if (typeof s === "string") return s;
  }
  return null;
}

/** Rows bottom-up (as WebGL reads them) -> a copy with the top row first. */
function flipRows<T extends Uint8Array | Float32Array>(data: T, width: number, height: number, channels: number): T {
  const row = width * channels;
  const out = data.slice() as T;
  for (let y = 0; y < height; y++) out.set(data.subarray((height - 1 - y) * row, (height - y) * row), y * row);
  return out;
}

async function pngOf(rgba: Uint8Array, width: number, height: number): Promise<Blob> {
  for (let i = 3; i < rgba.length; i += 4) rgba[i] = 255; // opaque: canvas premultiplies alpha
  const canvas = new OffscreenCanvas(width, height);
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("no 2D canvas to encode the passes");
  ctx.putImageData(new ImageData(new Uint8ClampedArray(rgba), width, height), 0, 0);
  return canvas.convertToBlob({ type: "image/png" });
}

/** R + 256 G of each RGBA pixel. */
function idsOf(rgba: Uint8Array): Uint16Array {
  const out = new Uint16Array(rgba.length / 4);
  for (let i = 0; i < out.length; i++) out[i] = (rgba[4 * i] ?? 0) + 256 * (rgba[4 * i + 1] ?? 0);
  return out;
}

const VERTEX = /* glsl */ `
  varying vec3 vNormal;
  varying float vDepth;
  void main() {
    vec4 view = modelViewMatrix * vec4(position, 1.0);
    vNormal = normalize(normalMatrix * normal);
    vDepth = -view.z;
    gl_Position = projectionMatrix * view;
  }`;

const normalsMaterial = new THREE.ShaderMaterial({
  vertexShader: VERTEX,
  fragmentShader: /* glsl */ `
    varying vec3 vNormal;
    void main() {
      vec3 n = normalize(vNormal) * (gl_FrontFacing ? 1.0 : -1.0);
      gl_FragColor = vec4(n * 0.5 + 0.5, 1.0);
    }`,
  side: THREE.DoubleSide,
});

const depthMaterial = new THREE.ShaderMaterial({
  vertexShader: VERTEX,
  fragmentShader: /* glsl */ `
    varying float vDepth;
    void main() { gl_FragColor = vec4(vDepth, 0.0, 0.0, 1.0); }`,
  side: THREE.DoubleSide,
});

function idMaterial(id: number): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    vertexShader: VERTEX,
    fragmentShader: /* glsl */ `
      uniform vec3 id;
      void main() { gl_FragColor = vec4(id, 1.0); }`,
    uniforms: { id: { value: new THREE.Vector3((id % 256) / 255, Math.floor(id / 256) / 255, 0) } },
    side: THREE.DoubleSide,
  });
}

export async function capturePasses(
  gl: THREE.WebGLRenderer,
  scene: THREE.Scene,
  view: THREE.PerspectiveCamera,
  long: LongSide,
): Promise<Passes> {
  const [width, height] = renderSize(view.aspect, long);
  const camera = view.clone();
  camera.layers.set(0); // the scene only: no on-screen guides
  camera.aspect = width / height;
  camera.updateProjectionMatrix();

  // Beauty, on the canvas at the pass size for one frame, read before it is shown.
  const size = gl.getSize(new THREE.Vector2());
  const ratio = gl.getPixelRatio();
  const beauty = new Uint8Array(width * height * 4);
  gl.setPixelRatio(1);
  gl.setSize(width, height, false);
  try {
    gl.setRenderTarget(null);
    gl.render(scene, camera);
    const ctx = gl.getContext();
    ctx.readPixels(0, 0, width, height, ctx.RGBA, ctx.UNSIGNED_BYTE, beauty);
  } finally {
    gl.setPixelRatio(ratio);
    gl.setSize(size.x, size.y, false);
  }

  // The other passes: plain materials, no background, no lines or helpers.
  const hidden: THREE.Object3D[] = [];
  type Painted = { material: THREE.Material | THREE.Material[] };
  const swapped: [Painted, Painted["material"]][] = [];
  const legend: Record<number, string> = {};
  const ids = new Map<string, number>();
  const materials = new Map<number, THREE.ShaderMaterial>();
  scene.traverse((o) => {
    if (!o.visible) return;
    if (o instanceof THREE.Line || o instanceof THREE.Points || o instanceof THREE.Sprite) hidden.push(o);
  });
  const background = scene.background;
  const clear = gl.getClearColor(new THREE.Color());
  const alpha = gl.getClearAlpha();
  const rt = new THREE.WebGLRenderTarget(width, height, { type: THREE.UnsignedByteType });
  const frt = new THREE.WebGLRenderTarget(width, height, { type: THREE.FloatType });
  const read8 = (target: THREE.WebGLRenderTarget) => {
    gl.setRenderTarget(target);
    gl.clear();
    gl.render(scene, camera);
    const out = new Uint8Array(width * height * 4);
    gl.readRenderTargetPixels(target, 0, 0, width, height, out);
    return flipRows(out, width, height, 4);
  };
  let normals: Uint8Array, idPixels: Uint8Array, depth: Float32Array;
  try {
    hidden.forEach((o) => (o.visible = false));
    scene.background = null;
    gl.setClearColor(0x000000, 0);

    scene.overrideMaterial = normalsMaterial;
    normals = read8(rt);

    scene.overrideMaterial = depthMaterial;
    gl.setRenderTarget(frt);
    gl.clear();
    gl.render(scene, camera);
    const rgba = new Float32Array(width * height * 4);
    gl.readRenderTargetPixels(frt, 0, 0, width, height, rgba);
    depth = flipRows(rgba, width, height, 4).filter((_, i) => i % 4 === 0);

    scene.overrideMaterial = null;
    scene.traverse((o) => {
      if (!(o instanceof THREE.Mesh) || !o.visible) return;
      const key = surfaceOf(o);
      let id = 0;
      if (key) {
        id = ids.get(key) ?? ids.size + 1;
        ids.set(key, id);
        legend[id] = key;
      }
      let m = materials.get(id);
      if (!m) materials.set(id, (m = idMaterial(id)));
      const mesh: Painted = o; // three types Mesh as Mesh<any, any>
      swapped.push([mesh, mesh.material]);
      mesh.material = m;
    });
    idPixels = read8(rt);
  } finally {
    swapped.forEach(([mesh, m]) => (mesh.material = m));
    materials.forEach((m) => m.dispose());
    hidden.forEach((o) => (o.visible = true));
    scene.overrideMaterial = null;
    scene.background = background;
    gl.setClearColor(clear, alpha);
    gl.setRenderTarget(null);
    rt.dispose();
    frt.dispose();
  }
  if (ids.size > 65535) throw new Error("too many surfaces in view for the id pass");

  return {
    width,
    height,
    beauty: await pngOf(flipRows(beauty, width, height, 4), width, height),
    normals: await pngOf(normals, width, height),
    ids: new Blob([idsOf(idPixels).buffer as ArrayBuffer]),
    depth: new Blob([depth.buffer as ArrayBuffer]),
    legend,
  };
}
