/** Pieces both 3D views share: walking at eye height, and an error boundary for models that
 * fail to load. */
import { useFrame, useThree } from "@react-three/fiber";
import { Component, useEffect, useRef, type ReactNode } from "react";
import * as THREE from "three";

export const EYE_HEIGHT = 1.6;
const WALK_SPEED = 1.4; // m/s, doubled with Shift

export class Fallback extends Component<{ fallback: ReactNode; children: ReactNode }, { failed: boolean }> {
  state = { failed: false };
  static getDerivedStateFromError() {
    return { failed: true };
  }
  render() {
    return this.state.failed ? this.props.fallback : this.props.children;
  }
}

export /** WASD on the floor plane at eye height while the pointer is locked. Starts level at `start`,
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
