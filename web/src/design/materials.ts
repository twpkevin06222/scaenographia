/** Scene materials as three.js materials, one per material id (shared by every surface using it).
 * PBR maps repeat every `uv_scale_m` metres: wall, floor and ceiling UVs are metres. A baked
 * texture (render/bake.py) covers its `uv_rect` once, clamped, unlit: its lighting is in it. */
import * as THREE from "three";
import { API } from "../api";
import type { Material } from "../types/scene";
import { placeBaked, type UvRect } from "./bakedUv";

const cache = new Map<string, THREE.Material>();
const loader = new THREE.TextureLoader();

function texture(path: string, scale: number, colour = false): THREE.Texture {
  const t = loader.load(`${API}/${path}`);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.repeat.set(1 / scale, 1 / scale);
  if (colour) t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

function baked(path: string, rect: UvRect): THREE.MeshBasicMaterial {
  const t = loader.load(`${API}/${path}`);
  t.colorSpace = THREE.SRGBColorSpace;
  placeBaked(t, rect);
  return new THREE.MeshBasicMaterial({ map: t, side: THREE.DoubleSide });
}

/** The material for `m`; a plain `fallback` colour when the surface has none. */
export function threeMaterial(m: Material | undefined, fallback: string): THREE.Material {
  const key = m ? `${m.id}|${m.base_color}|${m.maps.base_color ?? ""}` : `plain|${fallback}`;
  const hit = cache.get(key);
  if (hit) return hit;
  if (m?.kind === "baked" && m.uv_rect && m.maps.base_color) {
    const mat = baked(m.maps.base_color, m.uv_rect);
    cache.set(key, mat);
    return mat;
  }
  const mat = new THREE.MeshStandardMaterial({ color: m?.base_color ?? fallback, side: THREE.DoubleSide });
  if (m) {
    const { maps, uv_scale_m: s } = m;
    mat.roughness = maps.roughness ? 1 : m.roughness; // a map's value is multiplied by these
    mat.metalness = maps.metalness ? 1 : m.metalness;
    if (maps.base_color) {
      mat.map = texture(maps.base_color, s, true);
      mat.color.set("#ffffff");
    }
    if (maps.normal) mat.normalMap = texture(maps.normal, s);
    // A packed glTF ARM map is the same file for all three: three reads R, G, B respectively.
    if (maps.roughness) mat.roughnessMap = texture(maps.roughness, s);
    if (maps.metalness) mat.metalnessMap = texture(maps.metalness, s);
    if (maps.ao) mat.aoMap = texture(maps.ao, s);
  }
  cache.set(key, mat);
  return mat;
}

/** The material a surface key resolved to, if any; with `showBaked` false, a baked texture gives
 * way to the material it was baked over. */
export function surfaceMaterial(
  r: { surfaces: Record<string, { material_id: string | null }>; materials: Record<string, Material> },
  key: string,
  showBaked = true,
): Material | undefined {
  const id = r.surfaces[key]?.material_id;
  const m = id ? r.materials[id] : undefined;
  if (showBaked || m?.kind !== "baked" || !m.provenance) return m;
  const under = m.provenance.fallback_material_id;
  return under ? r.materials[under] : undefined;
}
