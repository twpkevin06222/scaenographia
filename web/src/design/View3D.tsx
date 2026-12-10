/** The 3D view of the resolved scene. It owns no data: walls are the server's meshes (one GLB per
 * wall, fetched by a key that only changes with the wall), floors and ceilings come from the
 * derived room polygons, objects are catalogue GLBs at their resolved poses. Selection and edits
 * go through the same store as the 2D plan, so each view follows the other. */
import { Edges, OrbitControls, PointerLockControls, useGLTF } from "@react-three/drei";
import { Canvas, useThree, type ThreeEvent } from "@react-three/fiber";
import { Suspense, useEffect, useMemo, useRef, useState, type RefObject } from "react";
import * as THREE from "three";
import { API } from "../api";
import { EYE_HEIGHT, Fallback, WalkMovement } from "../components/three";
import type {
  DerivedRoom,
  Pose,
  ResolvedBuiltIn,
  ResolvedModule,
  ResolvedScene,
  SavedView,
  SceneObject,
} from "../types/scene";
import { itemFor, loadDaylight, wallGlbUrl, type CatalogItem } from "./api";
import { GUIDE_LAYER, Lighting, SunGuide } from "./Lighting3D";
import type { Daylight } from "./schema";
import { capturePasses, type Passes } from "./capture";
import type { LongSide } from "./renderSize";
import { frontUvBox } from "./bakedUv";
import { surfaceMaterial, threeMaterial } from "./materials";
import { RenderPanel } from "./RenderPanel";
import { useDesign } from "./store";

type Mode = "orbit" | "walk" | "dollhouse";
const PRESETS = [
  ["morning", "Morning"],
  ["midday", "Midday"],
  ["golden_hour", "Golden hour"],
  ["evening", "Evening"],
] as const;
const clock = (m: number) => `${String(Math.floor(m / 60)).padStart(2, "0")}:${String(m % 60).padStart(2, "0")}`;
type Camera = Omit<SavedView, "name">;
/** What the toolbar (outside the canvas) can ask of the camera. */
type CameraLink = { read: () => Camera; go: (v: Camera) => void; capture: (long: LongSide) => Promise<Passes> };

const DEFAULT_HEIGHT = 2.6;
const SELECTED = "#f0a030";
/** Plan (x, y) metres and a height -> three.js world (x, height, y): y is up in three.js. */
const world = (x: number, y: number, h = 0) => new THREE.Vector3(x, h, y);
const toPlan = (v: THREE.Vector3): [number, number, number] => [v.x, v.z, v.y];

/** OrbitControls' target and update(), when those are the active controls (walk has none). */
function orbit(controls: unknown): { target: THREE.Vector3; update: () => void } | null {
  if (typeof controls !== "object" || controls === null || !("target" in controls) || !("update" in controls))
    return null;
  const { target, update } = controls;
  return target instanceof THREE.Vector3 && typeof update === "function"
    ? { target, update: () => void update.call(controls) }
    : null;
}

function stop(e: ThreeEvent<MouseEvent>, then: () => void) {
  e.stopPropagation();
  then();
}

type Face = "a" | "b" | "edge";
const FACES: Face[] = ["a", "b", "edge"];
const WALL_COLOUR = "#ece8e0";
const highlight = new THREE.MeshStandardMaterial({ color: SELECTED, side: THREE.DoubleSide });

/** A wall's GLB: faces "a" (left of a->b) and "b" each take their surface's material; "edge"
 * (top, ends, reveals) stays plain. Clicking a face selects that surface. */
function Wall(props: {
  wallId: string;
  url: string;
  materials: Partial<Record<Face, THREE.Material>>;
  selected: Face | "all" | null;
  onSelect: (face: Face) => void;
}) {
  const { wallId, url, materials, selected, onSelect } = props;
  const { scene } = useGLTF(url, false); // no Draco: its decoder would come from a CDN
  const parts = useMemo(() => {
    const found: { face: Face; geometry: THREE.BufferGeometry }[] = [];
    scene.traverse((o) => {
      const g: unknown = o instanceof THREE.Mesh ? o.geometry : null; // three types Mesh geometry as any
      const face = FACES.find((f) => f === o.name);
      if (face && g instanceof THREE.BufferGeometry) found.push({ face, geometry: g as THREE.BufferGeometry });
    });
    return found;
  }, [scene]);
  return (
    <>
      {parts.map(({ face, geometry }) => (
        <mesh
          key={face}
          geometry={geometry}
          userData={{ surface: `wall:${wallId}:${face}` }}
          castShadow
          receiveShadow
          material={
            selected === "all" || selected === face
              ? highlight
              : (materials[face] ?? threeMaterial(undefined, WALL_COLOUR))
          }
          onClick={(e) => stop(e, () => onSelect(face))}
        />
      ))}
    </>
  );
}

/** A room's floor, or its ceiling at `height`, from the derived polygon (holes kept). */
function Slab({
  room,
  height,
  surface,
  material,
  onSelect,
}: {
  room: DerivedRoom;
  surface: string;
  height: number;
  material: THREE.Material;
  onSelect: () => void;
}) {
  const geometry = useMemo(() => {
    if (!room.polygon) return null;
    const shape = new THREE.Shape(room.polygon.exterior.map(([x, y]) => new THREE.Vector2(x, y)));
    shape.holes = room.polygon.holes.map((h) => new THREE.Path(h.map(([x, y]) => new THREE.Vector2(x, y))));
    const g = new THREE.ShapeGeometry(shape);
    g.rotateX(Math.PI / 2); // shape (x, y, 0) -> world (x, 0, y)
    g.translate(0, height, 0);
    return g;
  }, [room.polygon, height]);
  useEffect(() => () => geometry?.dispose(), [geometry]);
  if (!geometry) return null;
  return (
    <mesh
      geometry={geometry}
      material={material}
      userData={{ surface }}
      receiveShadow
      onClick={(e) => stop(e, onSelect)}
    />
  );
}

/** A catalogue model stretched to the object's box (w along x, h up, d along z), bottom centre at
 * the origin, front +z: the plan symbol's convention, so it matches the footprint on the plan. */
function Model(props: { url: string; w: number; d: number; h: number; material?: THREE.Material }) {
  const { url, w, d, h, material } = props;
  const { scene } = useGLTF(url, false);
  const fitted = useMemo(() => {
    const model = scene.clone();
    const box = new THREE.Box3().setFromObject(model);
    const size = box.getSize(new THREE.Vector3());
    const fit = (want: number, have: number) => (have > 1e-6 ? want / have : 1);
    model.scale.set(fit(w, size.x), fit(h, size.y), fit(d, size.z));
    const c = box.getCenter(new THREE.Vector3());
    model.position.set(-c.x * model.scale.x, -box.min.y * model.scale.y, -c.z * model.scale.z);
    model.traverse((o) => {
      if (!(o instanceof THREE.Mesh)) return;
      o.castShadow = true;
      if (material) o.material = material; // the clone shares geometry; only this copy changes
    });
    return model;
  }, [scene, w, d, h, material]);
  return <primitive object={fitted} />;
}

function SceneObjectModel(props: {
  obj: SceneObject;
  pose: Pose;
  item: CatalogItem | undefined;
  material: THREE.Material | undefined;
  selected: boolean;
  onSelect: () => void;
}) {
  const { obj, pose, item, material, selected, onSelect } = props;
  const { w, d, h } = obj.dims;
  const box = (
    <mesh position={[0, h / 2, 0]} castShadow>
      <boxGeometry args={[w, h, d]} />
      {material ? <primitive object={material} attach="material" /> : <meshStandardMaterial color="#8aa4c0" />}
    </mesh>
  );
  return (
    // SVG's rotate(yaw) on the plan turns +x towards +y; about three.js's y axis that is -yaw.
    <group position={world(pose.x, pose.y)} rotation={[0, -THREE.MathUtils.degToRad(pose.yaw), 0]}>
      <group onClick={(e) => stop(e, onSelect)} userData={{ surface: `object:${obj.id}:body` }}>
        {item ? (
          <Fallback fallback={box}>
            <Suspense fallback={box}>
              <Model url={`${API}/${item.glb}`} w={w} d={d} h={h} material={material} />
            </Suspense>
          </Fallback>
        ) : (
          box
        )}
      </group>
      {selected && (
        <mesh position={[0, h / 2, 0]} raycast={() => null}>
          <boxGeometry args={[w + 0.04, h + 0.04, d + 0.04]} />
          <meshBasicMaterial visible={false} />
          <Edges color={SELECTED} />
        </mesh>
      )}
    </group>
  );
}

const TOP = 0.03; // worktop or top slab, metres

/** A module's box, `body` high. With `sides`, the front is baked: its face takes the front material
 * with UVs in the run's metres (along the run, height above the floor), as render/bake.py bakes
 * it, and the other faces take `sides`. */
function ModuleBody(props: {
  m: ResolvedModule;
  body: number;
  front: THREE.Material;
  sides: THREE.Material | undefined;
  surface: string;
  onSelect: () => void;
  children?: React.ReactNode;
}) {
  const { m, body, front, sides, surface, onSelect, children } = props;
  const baked = sides !== undefined;
  const geometry = useMemo(
    () => (baked ? frontUvBox(m, body) : new THREE.BoxGeometry(m.w, body, m.d)),
    // eslint-disable-next-line react-hooks/exhaustive-deps -- the box only depends on these
    [m.w, m.d, m.x, m.y, m.yaw, m.z, body, baked],
  );
  useEffect(() => () => geometry.dispose(), [geometry]);
  return (
    <mesh
      geometry={geometry}
      material={sides ? [sides, sides, sides, sides, front, sides] : front}
      position={[0, body / 2, 0]}
      userData={{ surface }}
      castShadow
      receiveShadow
      onClick={(e) => stop(e, onSelect)}
    >
      {children}
    </mesh>
  );
}

/** A built-in run: a box per module in the front material, base units under a top slab. Click the
 * top for the worktop surface, anything else for the fronts. */
function BuiltInModel(props: {
  id: string;
  b: ResolvedBuiltIn;
  front: THREE.Material;
  sides?: THREE.Material; // a baked front: what its other faces show
  top: THREE.Material;
  selected: boolean;
  onSelect: (part: "front" | "top") => void;
}) {
  const { id, b, front, sides, top, selected, onSelect } = props;
  return (
    <group>
      {b.modules.map((m, i) => {
        const slab = m.z === 0 && m.h < 1.2;
        const body = slab ? m.h - TOP : m.h;
        return (
          <group key={i} position={world(m.x, m.y, m.z)} rotation={[0, -THREE.MathUtils.degToRad(m.yaw), 0]}>
            <ModuleBody
              m={m}
              body={body}
              front={front}
              sides={sides}
              surface={`builtin:${id}:front`}
              onSelect={() => onSelect("front")}
            >
              {selected && <Edges color={SELECTED} />}
            </ModuleBody>
            {slab && (
              <mesh
                position={[0, m.h - TOP / 2, 0.01]}
                material={top}
                userData={{ surface: `builtin:${id}:top` }}
                castShadow
                receiveShadow
                onClick={(e) => stop(e, () => onSelect("top"))}
              >
                <boxGeometry args={[m.w, TOP, m.d + 0.02]} />
              </mesh>
            )}
          </group>
        );
      })}
    </group>
  );
}

/** Puts the camera at an overview of `focus` when the variant, room or mode changes. */
function Frame({ focus, mode }: { focus: THREE.Box3; mode: Mode }) {
  const { camera, controls } = useThree();
  useEffect(() => {
    if (mode === "walk") return;
    const c = focus.getCenter(new THREE.Vector3());
    const r = focus.getSize(new THREE.Vector3()).length() / 2;
    // Dollhouse looks steeply down into the open rooms; orbit starts at a 3/4 view.
    const offset = mode === "dollhouse" ? new THREE.Vector3(0.25, 2, 0.6) : new THREE.Vector3(1, 0.9, 1);
    camera.position.copy(c).addScaledVector(offset.normalize(), Math.max(r * 2, 7));
    camera.lookAt(c);
    const o = orbit(controls);
    if (o) {
      o.target.copy(c);
      o.update();
    }
  }, [focus, mode, camera, controls]);
  return null;
}

/** Lets the toolbar read and move the camera, in plan coordinates. */
function CameraBridge({ linkRef }: { linkRef: RefObject<CameraLink | null> }) {
  const { camera, get, gl, scene } = useThree();
  useEffect(() => {
    const target = () =>
      orbit(get().controls)?.target ?? camera.position.clone().add(camera.getWorldDirection(new THREE.Vector3()));
    linkRef.current = {
      read: () => ({
        eye: toPlan(camera.position),
        target: toPlan(target()),
        fov_deg: camera instanceof THREE.PerspectiveCamera ? camera.fov : 50,
      }),
      go: (v) => {
        camera.position.copy(world(v.eye[0], v.eye[1], v.eye[2]));
        const t = world(v.target[0], v.target[1], v.target[2]);
        if (camera instanceof THREE.PerspectiveCamera) {
          camera.fov = v.fov_deg;
          camera.updateProjectionMatrix();
        }
        camera.lookAt(t);
        const o = orbit(get().controls);
        if (o) {
          o.target.copy(t);
          o.update();
        }
      },
      capture: (long) => {
        if (!(camera instanceof THREE.PerspectiveCamera)) throw new Error("renders need a perspective camera");
        return capturePasses(gl, scene, camera, long);
      },
    };
    return () => {
      linkRef.current = null;
    };
  }, [camera, get, gl, scene, linkRef]);
  return null;
}

function heightOf(r: ResolvedScene, room: DerivedRoom): number {
  const walls = r.scene.walls.filter((w) => room.wall_ids.includes(w.id) && w.kind !== "boundary");
  return walls.length ? Math.max(...walls.map((w) => w.height)) : DEFAULT_HEIGHT;
}

export function View3D({
  projectId,
  catalog,
  fixed,
}: {
  projectId: string;
  catalog: Record<string, CatalogItem>;
  /** Show this variant read-only (compare mode) instead of the one being edited. */
  fixed?: { id: string; resolved: ResolvedScene };
}) {
  const design = useDesign();
  const { variants, selection, select, saveViews } = design;
  const r = fixed ? fixed.resolved : design.resolved;
  const variantId = fixed ? fixed.id : design.variantId;
  const [mode, setMode] = useState<Mode>("orbit");
  const [showBaked, setShowBaked] = useState(true); // baked render textures, or the materials under them
  const [isolate, setIsolate] = useState<string | null>(null);
  const [view, setView] = useState("");
  const link = useRef<CameraLink | null>(null);
  const [day, setDay] = useState(() => new Date().toISOString().slice(0, 10));
  const [daylight, setDaylight] = useState<Daylight | null>(null);
  const [minute, setMinute] = useState<number | null>(null); // null: evening, lamps only
  const [sunShadows, setSunShadows] = useState(true);
  const [guides, setGuides] = useState(true);
  const site = r?.scene.site;
  const north = r?.scene.north_deg;
  useEffect(() => {
    if (!variantId) return;
    let live = true;
    loadDaylight(projectId, variantId, day).then(
      (d) => {
        if (!live) return;
        setDaylight(d);
        setMinute((m) => m ?? d.presets.midday ?? null);
      },
      () => live && setDaylight(null),
    );
    return () => {
      live = false;
    };
    // refetch when the site or north changes, not on every edit
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [projectId, variantId, day, JSON.stringify(site), north]);
  const sun = daylight && minute !== null ? (daylight.path.find((p) => p.minute === minute) ?? null) : null;
  const views = variants.find((v) => v.id === variantId)?.views ?? [];
  // The lighting preset the view is at, for the render prompt: lamps only is "evening".
  const preset =
    minute === null
      ? "evening"
      : (PRESETS.find(([k]) => k !== "evening" && daylight?.presets[k] === minute)?.[0] ?? null);

  const room = isolate ? r?.rooms.find((x) => x.id === isolate) : undefined;
  const shownWalls = room ? new Set(room.wall_ids) : null;
  const loaded = r !== null;
  const focus = useMemo(() => {
    const box = new THREE.Box3();
    const pts = room?.polygon?.exterior ?? r?.walls.flatMap((g) => g.footprint.exterior) ?? [];
    pts.forEach(([x, y]) => box.expandByPoint(world(x, y)));
    return box.isEmpty() ? new THREE.Box3(world(-3, -3), world(3, 3)) : box;
    // Re-frame on a new variant, room or mode; not on every edit.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [variantId, isolate, loaded]);
  const walkFrom = useMemo(() => {
    const seed = room?.seed ?? r?.rooms[0]?.seed;
    const c = seed ? world(seed[0], seed[1]) : focus.getCenter(new THREE.Vector3());
    return { start: c, toward: c.clone().add(new THREE.Vector3(1, 0, 0)) };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [focus, mode]);

  if (!r || !variantId) return <div className="view-3d empty">No variant to show.</div>;
  const selectedId = selection?.id;
  const surface = selection?.surface;
  const openingWall =
    selection?.kind === "opening" ? r.scene.openings.find((o) => o.id === selection.id)?.wall_id : undefined;
  const mat = (key: string, fallback: string) => threeMaterial(surfaceMaterial(r, key, showBaked), fallback);
  const hasBaked = Object.values(r.materials).some((m) => m.kind === "baked");
  const bakedFront = (id: string) =>
    showBaked && surfaceMaterial(r, `builtin:${id}:front`)?.kind === "baked"
      ? threeMaterial(surfaceMaterial(r, `builtin:${id}:front`, false), "#f2efe9")
      : undefined;
  const wallSelected = (id: string): Face | "all" | null => {
    if (openingWall === id || (selectedId === id && !surface)) return "all";
    if (surface === `wall:${id}:a`) return "a";
    if (surface === `wall:${id}:b`) return "b";
    return selectedId === id ? "all" : null;
  };

  function saveView() {
    const cam = link.current?.read();
    const name = cam && window.prompt("Name this view", `View ${views.length + 1}`)?.trim();
    if (!cam || !name) return;
    void saveViews([...views.filter((v) => v.name !== name), { name, ...cam }]);
    setView(name);
  }

  return (
    <div className="view-3d">
      <div className="toolbar">
        {(["orbit", "walk", "dollhouse"] as const).map((m) => (
          <button key={m} className={mode === m ? "active" : ""} onClick={() => setMode(m)}>
            {m === "orbit" ? "Orbit" : m === "walk" ? "Walk" : "Dollhouse"}
          </button>
        ))}
        {mode === "walk" && (
          <button id="walk3d-start" title="Esc releases the mouse">
            Click to look · WASD to move
          </button>
        )}
        <select value={isolate ?? ""} onChange={(e) => setIsolate(e.target.value || null)} title="Show one room">
          <option value="">All rooms</option>
          {r.rooms
            .filter((x) => x.polygon)
            .map((x) => (
              <option key={x.id} value={x.id}>
                {x.label}
              </option>
            ))}
        </select>
        <span className="sep" />
        <select
          value={view}
          title="Saved views: renders and exports reuse them"
          onChange={(e) => {
            setView(e.target.value);
            const v = views.find((x) => x.name === e.target.value);
            if (v) link.current?.go(v);
          }}
        >
          <option value="">Views…</option>
          {views.map((v) => (
            <option key={v.name}>{v.name}</option>
          ))}
        </select>
        {!fixed && <button onClick={saveView}>Save view</button>}
        {hasBaked && (
          <button
            className={showBaked ? "active" : ""}
            title="Show the textures baked from approved renders, or the materials under them"
            onClick={() => setShowBaked((b) => !b)}
          >
            {showBaked ? "Baked" : "Materials"}
          </button>
        )}
        {!fixed && (
          <RenderPanel
            projectId={projectId}
            variantId={variantId}
            view={view || null}
            lighting={preset}
            capture={async (long) => {
              const l = link.current;
              if (!l) throw new Error("the 3D view is not ready");
              select(null); // no selection highlight in the beauty pass
              await new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)));
              return { camera: l.read(), passes: await l.capture(long) };
            }}
          />
        )}
        <span className="sep" />
        {PRESETS.map(([key, label]) => {
          const at = key === "evening" ? null : (daylight?.presets[key] ?? undefined);
          return (
            <button
              key={key}
              disabled={at === undefined}
              className={at !== undefined && minute === at ? "active" : ""}
              title={at === null ? "Artificial light only" : at === undefined ? "No sun then" : clock(at)}
              onClick={() => at !== undefined && setMinute(at)}
            >
              {label}
            </button>
          );
        })}
        <input
          type="range"
          min={0}
          max={1430}
          step={10}
          value={minute ?? 1290}
          title="Time of day"
          onChange={(e) => setMinute(Number(e.target.value))}
        />
        <span className="clock">
          {minute === null ? "lamps only" : `${clock(minute)}${sun && sun.elevation <= 0 ? " (night)" : ""}`}
        </span>
        <input type="date" value={day} onChange={(e) => e.target.value && setDay(e.target.value)} title="Date" />
        <button
          className={sunShadows ? "active" : ""}
          aria-pressed={sunShadows}
          title="Sunlight casts shadows"
          onClick={() => setSunShadows((v) => !v)}
        >
          Sun shadows
        </button>
        <button
          className={guides ? "active" : ""}
          aria-pressed={guides}
          title="Show where the sunlight comes from (never in renders)"
          onClick={() => setGuides((v) => !v)}
        >
          Sun direction
        </button>
        {view && !fixed && (
          <button
            onClick={() => {
              void saveViews(views.filter((v) => v.name !== view));
              setView("");
            }}
          >
            Delete view
          </button>
        )}
      </div>
      <Canvas
        shadows
        camera={{ fov: 50, near: 0.05, far: 500 }}
        onCreated={({ camera }) => camera.layers.enable(GUIDE_LAYER)}
        onPointerMissed={() => select(null)}
      >
        <color attach="background" args={["#dfe3e8"]} />
        <Lighting
          r={r}
          focus={focus}
          sun={sun}
          sunShadows={sunShadows}
          shown={(roomId) => !isolate || roomId === isolate}
          selectedId={selection?.kind === "light" ? selection.id : undefined}
          onSelect={(id) => select({ kind: "light", id })}
        />
        {guides && sun && sun.elevation > 0 && <SunGuide focus={focus} sun={sun} />}
        {r.meshes
          .filter((m) => !shownWalls || shownWalls.has(m.wall_id))
          .map((m) => (
            <Fallback key={m.wall_id} fallback={null}>
              <Suspense fallback={null}>
                <Wall
                  wallId={m.wall_id}
                  url={wallGlbUrl(projectId, variantId, m.key)}
                  materials={{ a: mat(`wall:${m.wall_id}:a`, WALL_COLOUR), b: mat(`wall:${m.wall_id}:b`, WALL_COLOUR) }}
                  selected={wallSelected(m.wall_id)}
                  onSelect={(face) =>
                    select({
                      kind: "wall",
                      id: m.wall_id,
                      ...(face === "edge" ? {} : { surface: `wall:${m.wall_id}:${face}` }),
                    })
                  }
                />
              </Suspense>
            </Fallback>
          ))}
        {r.rooms
          .filter((x) => !isolate || x.id === isolate)
          .map((x) => (
            <group key={x.id}>
              <Slab
                room={x}
                height={0}
                surface={`floor:${x.id}`}
                material={
                  selectedId === x.id && surface !== `ceiling:${x.id}` ? highlight : mat(`floor:${x.id}`, "#c4ab88")
                }
                onSelect={() => select({ kind: "room", id: x.id, surface: `floor:${x.id}` })}
              />
              {mode !== "dollhouse" && (
                <Slab
                  room={x}
                  height={heightOf(r, x)}
                  surface={`ceiling:${x.id}`}
                  material={surface === `ceiling:${x.id}` ? highlight : mat(`ceiling:${x.id}`, "#f6f4ef")}
                  onSelect={() => select({ kind: "room", id: x.id, surface: `ceiling:${x.id}` })}
                />
              )}
            </group>
          ))}
        {Object.entries(r.builtins)
          .filter(([, b]) => !isolate || b.room_id === isolate)
          .map(([id, b]) => (
            <BuiltInModel
              key={id}
              id={id}
              b={b}
              front={mat(`builtin:${id}:front`, "#f2efe9")}
              sides={bakedFront(id)}
              top={mat(`builtin:${id}:top`, "#9a9a96")}
              selected={selectedId === id}
              onSelect={(part) => select({ kind: "builtin", id, surface: `builtin:${id}:${part}` })}
            />
          ))}
        {r.scene.objects
          .filter((o) => !isolate || o.anchor.room_id === isolate)
          .map((o) => {
            const pose = r.poses[o.id];
            return (
              pose && (
                <SceneObjectModel
                  key={o.id}
                  obj={o}
                  pose={pose}
                  item={itemFor(catalog, o.asset_id ?? null, o.category)}
                  material={surfaceMaterial(r, `object:${o.id}:body`) && mat(`object:${o.id}:body`, "#8aa4c0")}
                  selected={selectedId === o.id}
                  onSelect={() => select({ kind: "object", id: o.id, surface: `object:${o.id}:body` })}
                />
              )
            );
          })}
        {mode === "walk" ? (
          <>
            <PointerLockControls makeDefault selector="#walk3d-start" />
            <WalkMovement start={walkFrom.start} toward={walkFrom.toward} eye={EYE_HEIGHT} />
          </>
        ) : (
          <OrbitControls makeDefault maxPolarAngle={mode === "dollhouse" ? Math.PI / 2.2 : Math.PI} />
        )}
        <Frame focus={focus} mode={mode} />
        <CameraBridge linkRef={link} />
      </Canvas>
    </div>
  );
}
