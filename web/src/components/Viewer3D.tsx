import { GizmoHelper, GizmoViewport, Line, OrbitControls, PointerLockControls, useGLTF } from "@react-three/drei";
import { SparkRenderer, SplatMesh } from "@sparkjsdev/spark";
import { Canvas, useFrame, useLoader, useThree } from "@react-three/fiber";
import { Component, Suspense, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import * as THREE from "three";
import { PLYLoader } from "three/examples/jsm/loaders/PLYLoader.js";
import { artifactUrl, assetUrl } from "../api";
import { wallElevation, wallLength } from "../lib/geometry";
import { useStore } from "../store";
import type { Opening, Room, SceneObject, Wall } from "../types/legacy_scene";

const EYE_HEIGHT = 1.6;
const WALK_SPEED = 1.4; // m/s, doubled with Shift

/** Plan (x, y) metres -> world (x, height, y); y is up in three.js. */
const world = (x: number, y: number, up = 0) => new THREE.Vector3(x, up, y);

/** Free GPU buffers of a memoized geometry when it is replaced or unmounted. */
function useDispose(value: { dispose(): void }) {
  useEffect(() => () => value.dispose(), [value]);
}

function WallMesh({ wall, openings, selected }: { wall: Wall; openings: Opening[]; selected: boolean }) {
  const select = useStore((s) => s.select);
  const geometry = useMemo(() => {
    const { outline, holes } = wallElevation(wall, openings);
    const shape = new THREE.Shape(outline.map(([u, v]) => new THREE.Vector2(u, v)));
    shape.holes = holes.map((h) => new THREE.Path(h.map(([u, v]) => new THREE.Vector2(u, v))));
    const g = new THREE.ExtrudeGeometry(shape, { depth: wall.thickness, bevelEnabled: false });
    g.translate(0, 0, -wall.thickness / 2); // centre the thickness on the wall's centreline
    // Wall frame -> world: u along a->b, v up, extrusion along the wall's normal.
    const len = wallLength(wall);
    const u = world((wall.b[0] - wall.a[0]) / len, (wall.b[1] - wall.a[1]) / len);
    const up = new THREE.Vector3(0, 1, 0);
    const n = new THREE.Vector3().crossVectors(u, up);
    g.applyMatrix4(new THREE.Matrix4().makeBasis(u, up, n).setPosition(world(wall.a[0], wall.a[1])));
    return g;
  }, [wall, openings]);
  useDispose(geometry);
  return (
    <mesh
      geometry={geometry}
      castShadow
      receiveShadow
      onClick={(e) => {
        e.stopPropagation();
        select({ kind: "wall", id: wall.id });
      }}
    >
      <meshStandardMaterial color={selected ? "#f0a030" : "#e8e4dc"} />
    </mesh>
  );
}

function Floor({ room }: { room: Room }) {
  const geometry = useMemo(() => {
    const g = new THREE.ShapeGeometry(new THREE.Shape(room.polygon.map(([x, y]) => new THREE.Vector2(x, y))));
    g.rotateX(Math.PI / 2); // shape (x, y, 0) -> world (x, 0, y)
    return g;
  }, [room]);
  useDispose(geometry);
  return (
    <mesh geometry={geometry} receiveShadow>
      <meshStandardMaterial color="#b9a07e" side={THREE.DoubleSide} />
    </mesh>
  );
}

/** Object frame: pos is the bottom centre (plan x, y, height z); yaw turns plan +x towards +y (clockwise seen from above); the front faces local +y. */
function objectTransform(o: SceneObject) {
  return {
    position: world(o.pos[0], o.pos[1], o.pos[2]),
    rotation: [0, -THREE.MathUtils.degToRad(o.yaw_deg), 0] as const,
  };
}

function BoxPlaceholder({ object }: { object: SceneObject }) {
  const [dx, dy, dz] = object.bbox;
  return (
    <group {...objectTransform(object)}>
      <mesh position={[0, dz / 2, 0]} castShadow>
        <boxGeometry args={[dx, dz, dy]} />
        <meshStandardMaterial color="#6b8cae" transparent opacity={0.8} />
      </mesh>
    </group>
  );
}

function Glb({ object, url }: { object: SceneObject; url: string }) {
  const { scene } = useGLTF(url, false); // no Draco decoder: it would be fetched from a CDN
  const [dx, dy, dz] = object.bbox;
  // Stretch the model to the object's bbox (plan width, depth, height -> three x, z, y) with its
  // bottom centre at the origin, so it shows the footprint the placement solver checked.
  const fitted = useMemo(() => {
    const model = scene.clone();
    const box = new THREE.Box3().setFromObject(model);
    const size = box.getSize(new THREE.Vector3());
    const fit = (want: number, have: number) => (have > 1e-6 ? want / have : 1);
    model.scale.set(fit(dx, size.x), fit(dz, size.y), fit(dy, size.z));
    const centre = box.getCenter(new THREE.Vector3());
    model.position.set(-centre.x * model.scale.x, -box.min.y * model.scale.y, -centre.z * model.scale.z);
    return model;
  }, [scene, dx, dy, dz]);
  return (
    <group {...objectTransform(object)}>
      <primitive object={fitted} />
    </group>
  );
}

class Fallback extends Component<{ fallback: ReactNode; children: ReactNode }, { failed: boolean }> {
  state = { failed: false };
  static getDerivedStateFromError() {
    return { failed: true };
  }
  render() {
    return this.state.failed ? this.props.fallback : this.props.children;
  }
}

function ObjectModel({ object, projectId }: { object: SceneObject; projectId: string }) {
  const box = <BoxPlaceholder object={object} />;
  if (!object.asset) return box;
  return (
    <Fallback fallback={box}>
      <Suspense fallback={box}>
        <Glb object={object} url={assetUrl(projectId, object.asset)} />
      </Suspense>
    </Fallback>
  );
}

/** The registered video point cloud (written by the register stage, in the recon frame), moved
 * onto the plan by capture.T_video_to_plan: misplaced walls show registration errors at a glance. */
function PointCloud({ url, toPlan }: { url: string; toPlan: number[][] }) {
  const source = useLoader(PLYLoader, url);
  const geometry = useMemo(() => {
    // plan (x, y, z up) -> three.js (x, z, y), after recon -> plan
    const planToWorld = new THREE.Matrix4().set(1, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1);
    const reconToPlan = new THREE.Matrix4().fromArray(toPlan.flat()).transpose(); // fromArray is column-major
    return source.clone().applyMatrix4(planToWorld.multiply(reconToPlan));
  }, [source, toPlan]);
  useDispose(geometry);
  return (
    <points geometry={geometry}>
      <pointsMaterial size={0.02} vertexColors />
    </points>
  );
}

/** The photoreal Gaussian splat (the splat stage's scene/splat.ply, already in world coordinates). */
function Splat({ url, onError }: { url: string; onError: (e: unknown) => void }) {
  const gl = useThree((s) => s.gl);
  const scene = useThree((s) => s.scene);
  useEffect(() => {
    const spark = new SparkRenderer({ renderer: gl });
    const mesh = new SplatMesh({ url });
    mesh.initialized.catch(onError);
    scene.add(spark, mesh);
    return () => {
      scene.remove(mesh, spark);
      mesh.dispose();
    };
  }, [gl, scene, url, onError]);
  return null;
}

/** Where to look from: the splat is sharp only near the cameras that made it. */
type PlacedSplat = { url: string; cameraHeight: number; start: THREE.Vector3; toward: THREE.Vector3 };

/** The project's placed splat: its URL, versioned by ETag so a refit is not served from cache,
 * and the height it was filmed from. null while there is none. */
function usePlacedSplat(projectId: string, capture: unknown): PlacedSplat | null {
  const [splat, setSplat] = useState<PlacedSplat | null>(null);
  useEffect(() => {
    const base = artifactUrl(projectId, "scene/splat.ply");
    Promise.all([
      fetch(base, { method: "HEAD", cache: "no-store" }),
      fetch(artifactUrl(projectId, "scene/splat.json"), { cache: "no-store" }),
    ])
      .then(async ([ply, info]) => {
        if (!ply.ok || !info.ok) {
          setSplat(null);
          return;
        }
        const { camera_height, start, toward } = (await info.json()) as {
          camera_height: number;
          start: [number, number, number];
          toward: [number, number, number];
        };
        setSplat({
          url: `${base}?v=${encodeURIComponent(ply.headers.get("etag") ?? "")}`,
          cameraHeight: camera_height,
          start: new THREE.Vector3(...start),
          toward: new THREE.Vector3(...toward),
        });
      })
      .catch(() => setSplat(null));
  }, [projectId, capture]); // register re-places the splat
  return splat;
}

/** WASD on the floor plane at eye height while the pointer is locked. Starts level at `start`,
 * facing `toward`. */
function WalkMovement({ start, toward, eye }: { start: THREE.Vector3; toward: THREE.Vector3; eye: number }) {
  const get = useThree((s) => s.get);
  const keys = useRef(new Set<string>());
  useEffect(() => {
    const down = (e: KeyboardEvent) => keys.current.add(e.code);
    const up = (e: KeyboardEvent) => keys.current.delete(e.code);
    window.addEventListener("keydown", down);
    window.addEventListener("keyup", up);
    const { camera } = get();
    camera.position.set(start.x, eye, start.z);
    camera.lookAt(toward.x, eye, toward.z);
    return () => {
      window.removeEventListener("keydown", down);
      window.removeEventListener("keyup", up);
    };
  }, [get, start, toward, eye]);
  useFrame(({ camera }, dt) => {
    const k = keys.current;
    const fwd = Number(k.has("KeyW") || k.has("ArrowUp")) - Number(k.has("KeyS") || k.has("ArrowDown"));
    const side = Number(k.has("KeyD") || k.has("ArrowRight")) - Number(k.has("KeyA") || k.has("ArrowLeft"));
    if (!fwd && !side) return;
    const dir = camera.getWorldDirection(new THREE.Vector3()).setY(0).normalize();
    const right = new THREE.Vector3().crossVectors(dir, camera.up).normalize();
    const speed = WALK_SPEED * (k.has("ShiftLeft") || k.has("ShiftRight") ? 2 : 1) * Math.min(dt, 0.1);
    camera.position.addScaledVector(dir, fwd * speed).addScaledVector(right, side * speed);
    camera.position.y = eye;
  });
  return null;
}

export function Viewer3D({ projectId }: { projectId: string }) {
  const { scene, selection } = useStore();
  const [walk, setWalk] = useState(false);
  const [showPoints, setShowPoints] = useState(true);
  const splat = usePlacedSplat(projectId, scene.capture);
  const [photoreal, setPhotoreal] = useState(false);
  const [splatError, setSplatError] = useState<string | null>(null);
  const onSplatError = useMemo(
    () => (e: unknown) => {
      setSplatError(String(e));
      setPhotoreal(false);
    },
    [],
  );

  // Frame the plan once, from the scene at mount time.
  const [center, radius] = useMemo(() => {
    const pts = [...scene.walls.flatMap((w) => [w.a, w.b]), ...scene.rooms.flatMap((r) => r.polygon)];
    if (pts.length === 0) return [world(0, 0), 5];
    const box = new THREE.Box3().setFromPoints(pts.map(([x, y]) => world(x, y)));
    return [box.getCenter(new THREE.Vector3()), Math.max(box.getSize(new THREE.Vector3()).length() / 2, 3)];
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const byWall = useMemo(() => {
    const m = new Map<string, Opening[]>();
    scene.openings.forEach((o) => m.set(o.wall_id, [...(m.get(o.wall_id) ?? []), o]));
    return m;
  }, [scene.openings]);
  const trajectory = scene.capture?.trajectory ?? [];
  // Walk from the capture's first pose along its path, else from the plan centre facing +x.
  const [walkStart, walkToward] = useMemo(
    () =>
      trajectory[0] && trajectory[1]
        ? [world(trajectory[0][0], trajectory[0][1]), world(trajectory[1][0], trajectory[1][1])]
        : [center, center.clone().add(new THREE.Vector3(1, 0, 0))],
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [walk],
  );

  return (
    <div className="viewer">
      <div className="toolbar">
        <button className={walk ? "" : "active"} onClick={() => setWalk(false)}>
          Orbit
        </button>
        <button className={walk ? "active" : ""} onClick={() => setWalk(true)}>
          Walk
        </button>
        {scene.capture && (
          <button className={showPoints ? "active" : ""} onClick={() => setShowPoints((v) => !v)}>
            Video points
          </button>
        )}
        {splat && (
          <button
            className={photoreal ? "active" : ""}
            title="The house as filmed (Gaussian splat), with your furniture in it. Walk goes at the filmed height, where it is sharpest."
            onClick={() => {
              setSplatError(null);
              setPhotoreal((v) => !v);
            }}
          >
            Photoreal
          </button>
        )}
        {splatError && <span className="error">photoreal view failed: {splatError}</span>}
        {walk && (
          <button id="walk-start" title="Esc releases the mouse">
            Click to look around · WASD to move
          </button>
        )}
      </div>
      <Canvas shadows camera={{ position: [center.x + radius, radius * 1.2, center.z + radius], fov: 55 }}>
        <color attach="background" args={["#20232a"]} />
        <ambientLight intensity={0.6} />
        <directionalLight position={[center.x + 5, 12, center.z + 8]} intensity={1.6} castShadow />
        {photoreal && splat ? (
          <Splat url={splat.url} onError={onSplatError} />
        ) : (
          <>
            {/* the plan's model; the splat already shows the real walls and floor */}
            <gridHelper args={[60, 60, "#555", "#333"]} position={[center.x, -0.001, center.z]} />
            {scene.rooms.map((r) => (
              <Floor key={r.id} room={r} />
            ))}
            {scene.walls.map((w) => (
              <WallMesh
                key={w.id}
                wall={w}
                openings={byWall.get(w.id) ?? []}
                selected={selection?.kind === "wall" && selection.id === w.id}
              />
            ))}
          </>
        )}
        {scene.objects.map((o) => (
          <ObjectModel key={o.id} object={o} projectId={projectId} />
        ))}
        {scene.capture && showPoints && !photoreal && (
          <Fallback fallback={null}>
            <Suspense fallback={null}>
              <PointCloud
                // the query changes when registration reruns, so a stale cached cloud is not reused
                url={`${artifactUrl(projectId, "scene/points_preview.ply")}?v=${scene.capture.T_video_to_plan.flat().join(",")}`}
                toPlan={scene.capture.T_video_to_plan}
              />
            </Suspense>
          </Fallback>
        )}
        {trajectory.length > 1 && !photoreal && (
          <Line points={trajectory.map(([x, y]) => world(x, y, 0.02))} color="#e0457b" lineWidth={3} />
        )}
        {walk ? (
          <>
            <PointerLockControls selector="#walk-start" />
            {photoreal && splat ? (
              <WalkMovement start={splat.start} toward={splat.toward} eye={splat.cameraHeight} />
            ) : (
              <WalkMovement start={walkStart} toward={walkToward} eye={EYE_HEIGHT} />
            )}
          </>
        ) : (
          <>
            <OrbitControls makeDefault target={center} />
            {/* world x, y, z are plan x, height, plan y; click an axis to look along it */}
            <GizmoHelper alignment="bottom-right" margin={[70, 70]}>
              <GizmoViewport
                labels={["x", "up", "y"]}
                axisColors={["#e5484d", "#46a758", "#3e63dd"]}
                labelColor="white"
              />
            </GizmoHelper>
          </>
        )}
      </Canvas>
    </div>
  );
}
