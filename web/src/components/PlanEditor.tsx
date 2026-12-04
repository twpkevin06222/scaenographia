import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { dist, newId, projectOnSegment, snapOpening, snapToEndpoint, type Vec2 } from "../lib/geometry";
import { pointAlong } from "../lib/geometry";
import type { Fit } from "../api";
import { useStore, type Tool } from "../store";
import type { Opening, Wall } from "../types/scene";

type View = { x: number; y: number; w: number; h: number };
type Drag =
  | { kind: "pan"; client: Vec2; view: View }
  | { kind: "wall"; id: string; grab: Vec2; a: Vec2; b: Vec2; started: boolean }
  | { kind: "end"; id: string; end: "a" | "b"; started: boolean }
  | { kind: "opening"; id: string; started: boolean };

const SNAP_PX = 12;
const DEFAULTS = {
  wall: { thickness: 0.15, height: 2.7 },
  door: { width: 0.9, height: 2.1, sill: 0 },
  window: { width: 1.2, height: 1.2, sill: 0.9 },
};
const TOOLS: [Tool, string][] = [
  ["select", "Select / move (V)"],
  ["wall", "Wall (W)"],
  ["door", "Door (D)"],
  ["window", "Window (N)"],
  ["reference", "Scale reference (R)"],
];

type Props = {
  imageUrl: string | null;
  videoFit: Fit | null;
};

/** SVG plan editor. Plan units are metres and SVG y points down, same as plan y. */
export function PlanEditor({ imageUrl, videoFit }: Props) {
  const { scene, metresPerPx, mirrored, selection, tool, select, setTool, commit, calibrate, mirrorPlan, beginDrag } =
    useStore();
  const { preview, undo, redo } = useStore();
  const svgRef = useRef<SVGSVGElement>(null);
  const drag = useRef<Drag | null>(null);
  const [size, setSize] = useState({ width: 1, height: 1 });
  const [view, setView] = useState<View>({ x: -1, y: -1, w: 12, h: 8 });
  const [cursor, setCursor] = useState<Vec2 | null>(null);
  const [draft, setDraft] = useState<Vec2 | null>(null); // wall chain or reference line start
  const [refLine, setRefLine] = useState<[Vec2, Vec2] | null>(null); // awaiting its real length
  const [showFit, setShowFit] = useState(true);
  const [loadedImg, setLoadedImg] = useState<{ url: string; w: number; h: number } | null>(null);
  const img = imageUrl && loadedImg?.url === imageUrl ? loadedImg : null;
  const px = view.w / size.width; // metres per screen pixel
  const tol = SNAP_PX * px;

  // Keep the viewBox aspect equal to the element's, so 1 screen px = `px` metres on both axes.
  useLayoutEffect(() => {
    const el = svgRef.current!;
    const ro = new ResizeObserver(([e]) => {
      const { width, height } = e.contentRect;
      if (width && height) {
        setSize({ width, height });
        setView((v) => ({ ...v, h: (v.w * height) / width }));
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  useEffect(() => {
    if (!imageUrl) return;
    const im = new Image();
    im.onload = () => setLoadedImg({ url: imageUrl, w: im.naturalWidth, h: im.naturalHeight });
    im.src = imageUrl;
  }, [imageUrl]);

  const fit = useCallback(() => {
    const pts: Vec2[] = scene.walls.flatMap((w) => [w.a, w.b]);
    scene.rooms.forEach((r) => pts.push(...r.polygon));
    if (img) pts.push([0, 0], [img.w * metresPerPx, img.h * metresPerPx]);
    if (pts.length === 0) pts.push([0, 0], [10, 10]);
    const xs = pts.map((p) => p[0]);
    const ys = pts.map((p) => p[1]);
    const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
    const aspect = size.height / size.width;
    const w = Math.max(x1 - x0, (y1 - y0) / aspect, 1) * 1.15;
    setView({ x: (x0 + x1) / 2 - w / 2, y: (y0 + y1) / 2 - (w * aspect) / 2, w, h: w * aspect });
  }, [scene, img, metresPerPx, size]);

  // Fit once the element has a real size, and again when the background image arrives.
  const fitted = useRef("");
  useEffect(() => {
    const key = `${size.width > 1}:${img?.w ?? 0}`;
    if (size.width > 1 && fitted.current !== key) {
      fitted.current = key;
      fit();
    }
  }, [size, img, fit]);

  // Wheel zoom around the cursor (non-passive so the page does not scroll).
  useEffect(() => {
    const el = svgRef.current!;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const p = toPlan(e);
      const f = Math.exp(e.deltaY * 0.0015);
      setView((v) => ({ x: p[0] - (p[0] - v.x) * f, y: p[1] - (p[1] - v.y) * f, w: v.w * f, h: v.h * f }));
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
  }, []);

  const cancel = useCallback(() => {
    setDraft(null);
    setRefLine(null);
    drag.current = null;
  }, []);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement) return;
      const mod = e.ctrlKey || e.metaKey;
      const k = e.key.toLowerCase();
      if (mod && k === "z") {
        e.preventDefault();
        if (e.shiftKey) redo();
        else undo();
      } else if (mod && k === "y") {
        e.preventDefault();
        redo();
      } else if (e.key === "Escape") {
        cancel();
        select(null);
      } else if ((e.key === "Delete" || e.key === "Backspace") && selection) {
        const { kind, id } = selection;
        commit((s) =>
          kind === "wall"
            ? { ...s, walls: s.walls.filter((w) => w.id !== id), openings: s.openings.filter((o) => o.wall_id !== id) }
            : { ...s, openings: s.openings.filter((o) => o.id !== id) },
        );
        select(null);
      } else if (!mod) {
        const tools: Record<string, Tool> = { v: "select", w: "wall", d: "door", n: "window", r: "reference" };
        if (tools[k]) {
          cancel();
          setTool(tools[k]);
        }
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [selection, commit, select, setTool, undo, redo, cancel]);

  function toPlan(e: { clientX: number; clientY: number }): Vec2 {
    const svg = svgRef.current!;
    const pt = new DOMPoint(e.clientX, e.clientY).matrixTransform(svg.getScreenCTM()!.inverse());
    return [pt.x, pt.y];
  }

  function startDrag(e: React.PointerEvent, d: Drag) {
    e.stopPropagation();
    svgRef.current!.setPointerCapture(e.pointerId);
    drag.current = d;
  }

  function onPointerDown(e: React.PointerEvent) {
    const p = toPlan(e);
    if (e.button === 1 || (e.button === 0 && tool === "select")) {
      select(null);
      return startDrag(e, { kind: "pan", client: [e.clientX, e.clientY], view });
    }
    if (e.button !== 0) return;
    if (tool === "wall") {
      const q = snapToEndpoint(p, scene.walls, tol);
      if (draft && dist(draft, q) > 0.01) {
        const wall: Wall = { id: newId("w"), a: draft, b: q, ...DEFAULTS.wall };
        commit((s) => ({ ...s, walls: [...s.walls, wall] }));
      }
      setDraft(q); // chain: the next wall starts where this one ended
    } else if (tool === "door" || tool === "window") {
      const d = DEFAULTS[tool];
      const hit = snapOpening(p, scene.walls, tol * 2, d.width);
      if (hit && d.sill + d.height <= hit.wall.height) {
        const o: Opening = {
          id: newId(tool === "door" ? "d" : "win"),
          wall_id: hit.wall.id,
          type: tool,
          offset: hit.offset,
          ...d,
        };
        commit((s) => ({ ...s, openings: [...s.openings, o] }));
        select({ kind: "opening", id: o.id });
      }
    } else if (tool === "reference") {
      if (!draft) return (setRefLine(null), setDraft(p));
      setDraft(null);
      if (dist(draft, p) > 1e-6) setRefLine([draft, p]); // the toolbar now asks for its real length
    }
  }

  function applyReference(real: number) {
    if (!refLine || !(real > 0)) return;
    const factor = real / dist(...refLine);
    calibrate(factor);
    setView((v) => ({ x: v.x * factor, y: v.y * factor, w: v.w * factor, h: v.h * factor }));
    setRefLine(null);
  }

  function onPointerMove(e: React.PointerEvent) {
    const p = toPlan(e);
    setCursor(p);
    const d = drag.current;
    if (!d) return;
    if (d.kind === "pan") {
      const [dx, dy] = [(e.clientX - d.client[0]) * px, (e.clientY - d.client[1]) * px];
      return setView({ ...d.view, x: d.view.x - dx, y: d.view.y - dy });
    }
    if (!d.started) {
      beginDrag(); // one undo step per drag, and none for a plain click
      d.started = true;
    }
    if (d.kind === "wall") {
      const [dx, dy] = [p[0] - d.grab[0], p[1] - d.grab[1]];
      const move = (q: Vec2): Vec2 => [q[0] + dx, q[1] + dy];
      preview((s) => ({ ...s, walls: s.walls.map((w) => (w.id === d.id ? { ...w, a: move(d.a), b: move(d.b) } : w)) }));
    } else if (d.kind === "end") {
      const q = snapToEndpoint(p, scene.walls, tol, d.id);
      preview((s) => ({ ...s, walls: s.walls.map((w) => (w.id === d.id ? { ...w, [d.end]: q } : w)) }));
    } else if (d.kind === "opening") {
      preview((s) => ({
        ...s,
        openings: s.openings.map((o) => {
          if (o.id !== d.id) return o;
          const w = s.walls.find((x) => x.id === o.wall_id)!;
          return { ...o, offset: projectOnSegment(p, w.a, w.b).along - o.width / 2 };
        }),
      }));
    }
  }

  const ghost = (() => {
    if (!cursor) return null;
    if (tool === "door" || tool === "window") {
      const hit = snapOpening(cursor, scene.walls, tol * 2, DEFAULTS[tool].width);
      if (!hit) return null;
      const [p0, p1] = [pointAlong(hit.wall, hit.offset), pointAlong(hit.wall, hit.offset + DEFAULTS[tool].width)];
      return (
        <line
          x1={p0[0]}
          y1={p0[1]}
          x2={p1[0]}
          y2={p1[1]}
          className={`opening ${tool} ghost`}
          strokeWidth={hit.wall.thickness * 1.4}
        />
      );
    }
    if (draft && (tool === "wall" || tool === "reference")) {
      const q = tool === "wall" ? snapToEndpoint(cursor, scene.walls, tol) : cursor;
      return (
        <g className={tool === "wall" ? "draft-wall" : "draft-ref"}>
          <line
            x1={draft[0]}
            y1={draft[1]}
            x2={q[0]}
            y2={q[1]}
            strokeWidth={tool === "wall" ? DEFAULTS.wall.thickness : 2 * px}
          />
          <text x={q[0] + 8 * px} y={q[1] - 8 * px} fontSize={13 * px}>
            {dist(draft, q).toFixed(2)}
          </text>
        </g>
      );
    }
    if (refLine) {
      const [a, b] = refLine;
      return (
        <g className="draft-ref">
          <line x1={a[0]} y1={a[1]} x2={b[0]} y2={b[1]} strokeWidth={2 * px} />
        </g>
      );
    }
    return null;
  })();

  const selectedWall = selection?.kind === "wall" ? scene.walls.find((w) => w.id === selection.id) : undefined;
  const isSel = (kind: string, id: string) => selection?.kind === kind && selection.id === id;
  const walls = new Map(scene.walls.map((w) => [w.id, w]));

  return (
    <div className="plan">
      <div className="toolbar">
        {TOOLS.map(([t, label]) => (
          <button key={t} className={tool === t ? "active" : ""} title={label} onClick={() => (cancel(), setTool(t))}>
            {label.split(" (")[0]}
          </button>
        ))}
        <button onClick={fit} title="Fit view">
          Fit
        </button>
        <button
          className={videoFit && showFit ? "active" : ""}
          disabled={!videoFit}
          title={
            videoFit
              ? "Show the last register run: the video's walls and camera path on the plan"
              : "Run register first"
          }
          onClick={() => setShowFit((v) => !v)}
        >
          Video fit
        </button>
        <button
          className={mirrored ? "active" : ""}
          disabled={!img}
          title="Flip plan and image left-right, for a home built as the plan's mirror image. Drops the video registration: rerun register."
          onClick={() => img && mirrorPlan((img.w * metresPerPx) / 2)}
        >
          Mirror
        </button>
        {refLine && (
          <form
            className="row reference"
            onSubmit={(e) => {
              e.preventDefault();
              applyReference(Number(new FormData(e.currentTarget).get("real")));
            }}
          >
            <label>
              Real length of the {dist(...refLine).toFixed(2)} line (m){" "}
              <input name="real" type="number" step="any" min="0" required autoFocus />
            </label>
            <button type="submit">Set scale</button>
            <button type="button" onClick={() => setRefLine(null)}>
              Cancel
            </button>
          </form>
        )}
        <span className="hint">
          {tool === "wall" && "Click to chain walls; Esc or right-click ends."}
          {tool === "reference" && "Click both ends of a known length."}
          {(tool === "door" || tool === "window") && "Click near a wall."}
          {tool === "select" && "Drag walls, ends and openings; Del deletes; drag empty space to pan."}
        </span>
      </div>
      <svg
        ref={svgRef}
        viewBox={`${view.x} ${view.y} ${view.w} ${view.h}`}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={() => (drag.current = null)}
        onPointerLeave={() => setCursor(null)}
        onContextMenu={(e) => (e.preventDefault(), setDraft(null))}
        className={`tool-${tool}`}
      >
        {img && imageUrl && (
          <image
            href={imageUrl}
            x={0}
            y={0}
            width={img.w * metresPerPx}
            height={img.h * metresPerPx}
            opacity={0.55}
            transform={mirrored ? `translate(${img.w * metresPerPx} 0) scale(-1 1)` : undefined}
          />
        )}
        {scene.rooms.map((r) => {
          const c = r.polygon.reduce(
            (a, p) => [a[0] + p[0] / r.polygon.length, a[1] + p[1] / r.polygon.length],
            [0, 0],
          );
          return (
            <g key={r.id} className="room">
              <polygon points={r.polygon.map((p) => p.join(",")).join(" ")} />
              <text x={c[0]} y={c[1]} fontSize={14 * px} textAnchor="middle">
                {r.label}
              </text>
            </g>
          );
        })}
        {scene.capture && scene.capture.trajectory.length > 1 && (
          <polyline
            className="trajectory"
            points={scene.capture.trajectory.map((p) => `${p[0]},${p[1]}`).join(" ")}
            strokeWidth={2 * px}
          />
        )}
        {scene.walls.map((w) => (
          <g key={w.id} className={`wall ${isSel("wall", w.id) ? "selected" : ""}`}>
            <line x1={w.a[0]} y1={w.a[1]} x2={w.b[0]} y2={w.b[1]} strokeWidth={w.thickness} />
            <line
              className="hit"
              x1={w.a[0]}
              y1={w.a[1]}
              x2={w.b[0]}
              y2={w.b[1]}
              strokeWidth={Math.max(w.thickness, 2 * tol)}
              onPointerDown={(e) => {
                if (tool !== "select" || e.button !== 0) return;
                select({ kind: "wall", id: w.id });
                startDrag(e, { kind: "wall", id: w.id, grab: toPlan(e), a: w.a, b: w.b, started: false });
              }}
            />
          </g>
        ))}
        {scene.openings.map((o) => {
          const w = walls.get(o.wall_id);
          if (!w) return null;
          const [p0, p1] = [pointAlong(w, o.offset), pointAlong(w, o.offset + o.width)];
          return (
            <line
              key={o.id}
              className={`opening ${o.type} ${isSel("opening", o.id) ? "selected" : ""}`}
              x1={p0[0]}
              y1={p0[1]}
              x2={p1[0]}
              y2={p1[1]}
              strokeWidth={Math.max(w.thickness * 1.4, 2 * tol * 0.6)}
              onPointerDown={(e) => {
                if (tool !== "select" || e.button !== 0) return;
                select({ kind: "opening", id: o.id });
                startDrag(e, { kind: "opening", id: o.id, started: false });
              }}
            />
          );
        })}
        {selectedWall &&
          (["a", "b"] as const).map((end) => (
            <circle
              key={end}
              className="handle"
              cx={selectedWall[end][0]}
              cy={selectedWall[end][1]}
              r={6 * px}
              strokeWidth={1.5 * px}
              onPointerDown={(e) =>
                tool === "select" && startDrag(e, { kind: "end", id: selectedWall.id, end, started: false })
              }
            />
          ))}
        {videoFit && showFit && (
          <g className={`fit ${videoFit.accepted ? "accepted" : "refused"}`}>
            {videoFit.video_walls.map(([x1, y1, x2, y2], i) => (
              <line key={i} x1={x1} y1={y1} x2={x2} y2={y2} strokeWidth={3 * px} />
            ))}
            <polyline points={videoFit.cameras.map((p) => p.join(",")).join(" ")} strokeWidth={2 * px} />
          </g>
        )}
        {ghost}
      </svg>
      {videoFit && showFit && <FitSummary fit={videoFit} />}
      <Inspector />
      {cursor && (
        <div className="coords">
          x {cursor[0].toFixed(2)} m · y {cursor[1].toFixed(2)} m · 1 px = {(metresPerPx * 100).toFixed(2)} cm
        </div>
      )}
    </div>
  );
}

/** The fit's scores in words, so a person can judge it alongside the overlay. */
function FitSummary({ fit }: { fit: Fit }) {
  const pct = (v: number) => `${Math.round(v * 100)}%`;
  return (
    <div className={`fit-summary ${fit.accepted ? "accepted" : "refused"}`}>
      <strong>Video fit {fit.accepted ? "accepted" : "refused"}</strong> (last register run)
      <div>
        {pct(fit.inlier_ratio)} of video walls within 15 cm of a plan wall · median gap{" "}
        {fit.median_residual_m.toFixed(2)} m
        {fit.outside_ratio !== undefined && ` · ${pct(fit.outside_ratio)} outside the plan, not scored`}
      </div>
      <div>
        scale {fit.scale.toFixed(2)} · rotation {fit.yaw_deg.toFixed(0)}° · {pct(fit.cameras_inside)} of camera path on
        the plan
      </div>
      {fit.reason && <div className="reason">{fit.reason}</div>}
      <div className="hint">Green/red lines: the video's walls. A good fit lies on the plan's walls.</div>
    </div>
  );
}

/** Numeric properties of the selected wall or opening; each field commits on blur/Enter. */
function Inspector() {
  const { scene, selection, commit } = useStore();
  if (!selection) return null;
  const wall = selection.kind === "wall" ? scene.walls.find((w) => w.id === selection.id) : undefined;
  const opening = selection.kind === "opening" ? scene.openings.find((o) => o.id === selection.id) : undefined;
  const item = wall ?? opening;
  if (!item) return null;
  const fields = wall ? (["thickness", "height"] as const) : (["width", "height", "sill"] as const);
  const set = (field: string, value: number) =>
    commit((s) =>
      wall
        ? { ...s, walls: s.walls.map((w) => (w.id === item.id ? { ...w, [field]: value } : w)) }
        : { ...s, openings: s.openings.map((o) => (o.id === item.id ? { ...o, [field]: value } : o)) },
    );
  return (
    <div className="inspector">
      <strong>{wall ? "Wall" : opening!.type}</strong> <code>{item.id}</code>
      {fields.map((f) => {
        const value = (item as unknown as Record<string, number>)[f];
        return (
          <label key={`${item.id}-${f}-${value}`}>
            {f} (m)
            <input
              type="number"
              step={0.05}
              min={f === "sill" ? 0 : 0.01}
              defaultValue={value}
              onKeyDown={(e) => e.key === "Enter" && e.currentTarget.blur()}
              onBlur={(e) => {
                const v = Number(e.currentTarget.value);
                if (Number.isFinite(v) && (f === "sill" ? v >= 0 : v > 0) && v !== value) set(f, v);
              }}
            />
          </label>
        );
      })}
    </div>
  );
}
