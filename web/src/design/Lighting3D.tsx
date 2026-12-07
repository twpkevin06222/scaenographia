/** Lighting in the 3D view: the scene's lights as physically based three.js lights (power in
 * lumens), the sun from the server's daylight path, sky light and a local environment map
 * (RoomEnvironment, built here: nothing is fetched). Exposure follows the daylight, so evening
 * scenes show what the artificial lights do. */
import { useThree } from "@react-three/fiber";
import { useEffect, useMemo } from "react";
import * as THREE from "three";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { RectAreaLightUniformsLib } from "three/examples/jsm/lights/RectAreaLightUniformsLib.js";
import type { ResolvedLight, ResolvedScene } from "../types/scene";
import type { Daylight } from "./schema";

RectAreaLightUniformsLib.init();

export type SunSample = Daylight["path"][number];

const SHADOWED_LIGHTS = 3; // the brightest non-strip lights cast shadows
const SUN_LUX = 1600; // at the zenith; interiors see the sun through windows, not open sky
const SKY_LUX = 120;
const NIGHT_LUX = 1.5;
const EXPOSURE_DAY = 0.012;
const EXPOSURE_NIGHT = 0.035;
const SELECTED = "#f0a030";

/** Plan (x, y) and a height -> three.js world (x, height, y). */
const world = (x: number, y: number, h = 0) => new THREE.Vector3(x, h, y);

/** 0 at night, 1 once the sun is 15 degrees up. */
export const dayFactor = (sun: SunSample | null) => (sun ? Math.min(Math.max(sun.elevation / 15, 0), 1) : 0);

function Environment({ intensity, exposure }: { intensity: number; exposure: number }) {
  const get = useThree((s) => s.get);
  useEffect(() => {
    const { gl, scene } = get();
    const pmrem = new THREE.PMREMGenerator(gl);
    const room = new RoomEnvironment();
    const env = pmrem.fromScene(room, 0.04).texture;
    room.dispose();
    pmrem.dispose();
    scene.environment = env;
    return () => {
      scene.environment = null;
      env.dispose();
    };
  }, [get]);
  useEffect(() => {
    const { gl, scene } = get();
    scene.environmentIntensity = intensity;
    gl.toneMapping = THREE.ACESFilmicToneMapping;
    gl.toneMappingExposure = exposure;
  }, [get, intensity, exposure]);
  return null;
}

function Sun({ sun, focus }: { sun: SunSample; focus: THREE.Box3 }) {
  const c = focus.getCenter(new THREE.Vector3());
  const r = Math.max(focus.getSize(new THREE.Vector3()).length() / 2, 5);
  const [dx, dy, dz] = sun.direction;
  const target = useMemo(() => new THREE.Object3D(), []);
  target.position.copy(c);
  // warmer and weaker near the horizon
  const colour = new THREE.Color("#ffb46b").lerp(new THREE.Color("#fff4e5"), Math.min(sun.elevation / 30, 1));
  return (
    <>
      <primitive object={target} />
      <directionalLight
        position={c.clone().add(world(dx, dy, dz).multiplyScalar(r * 3))}
        target={target}
        color={colour}
        intensity={SUN_LUX * Math.max(dz, 0)}
        castShadow
        shadow-mapSize={[2048, 2048]}
        shadow-bias={-0.0005}
        shadow-normalBias={0.02}
        shadow-camera-left={-r}
        shadow-camera-right={r}
        shadow-camera-top={r}
        shadow-camera-bottom={-r}
        shadow-camera-near={0.5}
        shadow-camera-far={r * 6}
      />
    </>
  );
}

function Lamp(props: { light: ResolvedLight; shadow: boolean; selected: boolean; onSelect: () => void }) {
  const { light: l, shadow, selected, onSelect } = props;
  const target = useMemo(() => new THREE.Object3D(), []);
  const pos = world(l.x, l.y, l.z);
  const glow = selected ? SELECTED : l.colour;
  const click = (e: { stopPropagation: () => void }) => {
    e.stopPropagation();
    onSelect();
  };
  if (l.kind === "strip") {
    return (
      // the strip faces down; its length runs along its yaw (as plan symbols do)
      <group position={pos} rotation={[0, -THREE.MathUtils.degToRad(l.yaw), 0]}>
        <rectAreaLight
          args={[l.colour, 1, Math.max(l.length_m, 0.05), 0.03]}
          power={l.lumens}
          rotation={[-Math.PI / 2, 0, 0]}
        />
        <mesh onClick={click}>
          <boxGeometry args={[Math.max(l.length_m, 0.05), 0.012, 0.03]} />
          <meshBasicMaterial color={glow} toneMapped={false} />
        </mesh>
      </group>
    );
  }
  if (l.kind === "downlight") {
    target.position.copy(world(l.x, l.y, 0));
    return (
      <>
        <primitive object={target} />
        <spotLight
          position={world(l.x, l.y, l.z - 0.03)}
          target={target}
          color={l.colour}
          power={l.lumens}
          angle={THREE.MathUtils.degToRad(Math.min(l.beam_deg, 170) / 2)}
          penumbra={0.5}
          decay={2}
          castShadow={shadow}
          shadow-mapSize={[512, 512]}
          shadow-bias={-0.0005}
        />
        <mesh position={world(l.x, l.y, l.z - 0.005)} rotation={[Math.PI / 2, 0, 0]} onClick={click}>
          <circleGeometry args={[0.05, 20]} />
          <meshBasicMaterial color={glow} side={THREE.DoubleSide} toneMapped={false} />
        </mesh>
      </>
    );
  }
  const size = l.kind === "pendant" ? 0.14 : 0.09;
  return (
    <>
      <pointLight
        position={pos}
        color={l.colour}
        power={l.lumens}
        decay={2}
        castShadow={shadow}
        shadow-mapSize={[512, 512]}
        shadow-bias={-0.001}
      />
      <mesh position={pos} onClick={click}>
        <sphereGeometry args={[size, 16, 12]} />
        <meshBasicMaterial color={glow} toneMapped={false} />
      </mesh>
    </>
  );
}

export function Lighting(props: {
  r: ResolvedScene;
  focus: THREE.Box3;
  sun: SunSample | null;
  shown: (roomId: string) => boolean;
  selectedId: string | undefined;
  onSelect: (id: string) => void;
}) {
  const { r, focus, sun, shown, selectedId, onSelect } = props;
  const day = dayFactor(sun);
  const lights = Object.entries(r.lights).filter(([, l]) => shown(l.room_id));
  const shadowed = new Set(
    lights
      .filter(([, l]) => l.kind !== "strip")
      .sort((a, b) => b[1].lumens - a[1].lumens)
      .slice(0, SHADOWED_LIGHTS)
      .map(([id]) => id),
  );
  return (
    <>
      <Environment intensity={0.05 + 0.6 * day} exposure={EXPOSURE_NIGHT + (EXPOSURE_DAY - EXPOSURE_NIGHT) * day} />
      <hemisphereLight args={["#dfe8ff", "#8a7f70", NIGHT_LUX + SKY_LUX * day]} />
      {sun && sun.elevation > 0 && <Sun sun={sun} focus={focus} />}
      {lights.map(([id, l]) => (
        <Lamp key={id} light={l} shadow={shadowed.has(id)} selected={selectedId === id} onSelect={() => onSelect(id)} />
      ))}
    </>
  );
}
