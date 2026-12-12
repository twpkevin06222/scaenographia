import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { API, artifactUrl } from "../api";
import type { MetaPatch, ProjectMeta } from "../meta";
import type { ResolvedScene, Wall } from "../types/scene";
import { itemFor, type CatalogItem } from "./api";
import { addOpening, addWall, moveWall, OPENING_DEFAULTS, updateOpening } from "./ops";
import {
  bounds,
  editRegion,
  legibleDimensions,
  type Dim,
  dist,
  newId,
  project,
  regionHandles,
  shapePath,
  snapOpening,
  snapPoint,
  sub,
  swingPaths,
  type Snap,
  transformObjects,
  type Vec2,
  parseLengthAngle,
  wallAngle,
  wallEnd,
} from "./plan";
import type { Op, Region } from "./schema";
import { BuiltInSymbols } from "./BuiltInsLayer";
import { CalibrationLayer } from "./CalibrationLayer";
import { LightLegend, LightSymbols } from "./LightsLayer";
import { useDesign } from "./store";
import { formatArea, formatLength, inputUnit, useUnits } from "../lib/units";

type View = { x: number; y: number; w: number; h: number };
type Drag =
  | { kind: "pan"; client: Vec2; view: View }
  | { kind: "wall"; wall: Wall; grab: Vec2 }
  | { kind: "end"; wall: Wall; end: "a" | "b" }
  | { kind: "opening"; id: string; wall: Wall; width: number }
  | { kind: "object"; ids: string[]; grab: Vec2 }
  | { kind: "region"; shape: "box" | "lasso"; pts: Vec2[] }
  | { kind: "regionEdit"; orig: Region; from: Vec2; handle: number | null };

const REGION_TOOLS: readonly string[] = ["box", "lasso", "line", "point", "select"];

const SNAP_PX = 10;

type PointerLike = { clientX: number; clientY: number; currentTarget: EventTarget | null };

/** The pointer in plan coordinates, from the SVG the event happened in. */
function planPoint(e: PointerLike): Vec2 {
  const svg = e.currentTarget instanceof Element ? e.currentTarget.closest("svg") : null;
  const ctm = svg?.getScreenCTM();
  if (!ctm) return [0, 0];
  const pt = new DOMPoint(e.clientX, e.clientY).matrixTransform(ctm.inverse());
  return [pt.x, pt.y];
}
const DIM_OFFSET_PX = 18;

type Props = {
  projectId: string;
  meta: ProjectMeta;
  saveMeta: (patch: MetaPatch) => void;
  catalog: Record<string, CatalogItem>;
};

/** The SVG plan: draws the resolved scene (and the ghost of a pending edit) and turns pointer
 * input into ops. */

export function PlanCanvas({ projectId, meta, saveMeta, catalog }: Props) {
  const {
    resolved,
    ghost,
    tool,
    wallKind,
    openingType,
    selection,
    picked,
    select,
    togglePick,
    apply,
    preview,
    region,
    proposal,
    setRegion,
  } = useDesign();
  const units = useUnits((s) => s.units);
  // A polyline region being clicked out; it belongs to the line tool.
  const [lineDraft, setLineDraft] = useState<{ tool: string; pts: Vec2[] }>({ tool, pts: [] });
  const linePts = lineDraft.tool === tool ? lineDraft.pts : [];
  const svgRef = useRef<SVGSVGElement>(null);
  const [drag, setDrag] = useState<Drag | null>(null);
  const [showLights, setShowLights] = useState(true);
  const dragOpsRef = useRef<Op[] | null>(null); // the drag's latest ops, saved on release
  const [size, setSize] = useState({ width: 1, height: 1 });
  const [view, setView] = useState<View>({ x: -1, y: -1, w: 14, h: 10 });
  // Wall chain / dimension / calibration start, and the snapped pointer; both belong to the tool
  // they were made with, so switching tools drops them.
  const [draft, setDraft] = useState<{ tool: string; start: Vec2 | null; cursor: Snap | null }>({
    tool,
    start: null,
    cursor: null,
  });
  const start = draft.tool === tool ? draft.start : null;
  const cursor = draft.tool === tool ? draft.cursor : null;
  const setStart = (s: Vec2 | null) => setDraft((d) => ({ tool, start: s, cursor: d.tool === tool ? d.cursor : null }));
  const setCursor = (c: Snap | null) => setDraft((d) => ({ tool, start: d.tool === tool ? d.start : null, cursor: c }));
  const [calibration, setCalibration] = useState<[Vec2, Vec2] | null>(null);
  const [image, setImage] = useState<{ url: string; w: number; h: number } | null>(null);
  const px = view.w / size.width; // metres per screen pixel
  const tol = SNAP_PX * px;
  const walls = useMemo(() => resolved?.scene.walls ?? [], [resolved]);
  const built = useMemo(() => walls.filter((w) => w.kind !== "boundary"), [walls]); // boundaries take no openings

  const imageUrl = meta.floorplan ? artifactUrl(projectId, meta.floorplan) : null;
  useEffect(() => {
    if (!imageUrl) return;
    const im = new Image();
    im.onload = () => setImage({ url: imageUrl, w: im.naturalWidth, h: im.naturalHeight });
    im.src = imageUrl;
  }, [imageUrl]);
  const underlay = imageUrl && image?.url === imageUrl ? image : null;

  useLayoutEffect(() => {
    const el = svgRef.current;
    if (!el) return;
    const ro = new ResizeObserver(([e]) => {
      if (!e) return;
      const { width, height } = e.contentRect;
      if (width && height) {
        setSize({ width, height });
        setView((v) => ({ ...v, h: (v.w * height) / width }));
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const fit = useCallback(() => {
    const pts: Vec2[] = walls.flatMap((w) => [w.a, w.b]);
    if (pts.length === 0) pts.push([0, 0], [10, 8]);
    const { x0, y0, x1, y1 } = bounds(pts);
    const aspect = size.height / size.width;
    const w = Math.max(x1 - x0, (y1 - y0) / aspect, 1) * 1.2;
    setView({ x: (x0 + x1) / 2 - w / 2, y: (y0 + y1) / 2 - (w * aspect) / 2, w, h: w * aspect });
  }, [walls, size]);

  const fitted = useRef(false);
  useEffect(() => {
    if (!fitted.current && resolved && size.width > 1) {
      fitted.current = true;
      fit();
    }
  }, [resolved, size, fit]);

  useEffect(() => {
    const el = svgRef.current;
    if (!el) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const p = planPoint({ clientX: e.clientX, clientY: e.clientY, currentTarget: el });
      const f = Math.exp(e.deltaY * 0.0015);
      setView((v) => ({ x: p[0] - (p[0] - v.x) * f, y: p[1] - (p[1] - v.y) * f, w: v.w * f, h: v.h * f }));
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
  }, []);

  // Escape ends a wall chain or a half-drawn line; tool changes drop them too.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      // A showing proposal is rejected first (DesignPage, whose listener runs after this one);
      // the region stays for another try. Otherwise Escape drops the region, or one being drawn.
      if (!useDesign.getState().proposal) setRegion(null);
      setDrag((d) => (d?.kind === "region" || d?.kind === "regionEdit" ? null : d));
      setDraft((d) => ({ ...d, start: null }));
      setLineDraft((d) => ({ ...d, pts: [] }));
      setCalibration(null);
      preview(null);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [preview, setRegion]);

  // Enter while drawing a wall: type its length (and angle) instead of clicking the end.
  useEffect(() => {
    if (tool !== "wall" || !start) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Enter" || (e.target instanceof HTMLElement && e.target.closest("input, textarea, select"))) return;
      e.preventDefault(); // not also a click on a focused toolbar button
      const here = cursor && dist(start, cursor.p) > 1e-6 ? cursor.p : null;
      const angle = here ? wallAngle(start, here) : 0;
      const u = inputUnit(units);
      const answer = window.prompt(
        `Wall length (${u.label}), and angle (° counter-clockwise from right), e.g. ${units === "metric" ? "3.5" : "138"}, 90`,
        here ? `${+(dist(start, here) / u.per).toFixed(u.per === 1 ? 2 : 1)}, ${angle}` : "",
      );
      if (answer === null) return;
      const got = parseLengthAngle(answer, angle);
      if (!got) {
        window.alert(`Not a length and angle: ${answer}`);
        return;
      }
      const end = wallEnd(start, got.length * u.per, got.angle);
      void apply([addWall(start, end, wallKind)]);
      setDraft({ tool, start: end, cursor: null }); // the chain goes on from the typed end
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [tool, start, cursor, wallKind, apply, units]);

  function beginDrag(e: React.PointerEvent, d: Drag) {
    e.stopPropagation();
    const svg = e.currentTarget instanceof Element ? e.currentTarget.closest("svg") : null;
    svg?.setPointerCapture(e.pointerId);
    setDrag(d);
  }

  function onPointerDown(e: React.PointerEvent) {
    if (e.button === 2) return;
    const p = planPoint(e);
    if (e.button === 1 || tool === "select" || tool === "room") {
      if (e.button === 0 && tool === "select") select(null);
      beginDrag(e, { kind: "pan", client: [e.clientX, e.clientY], view });
      return;
    }
    if (tool === "box" || tool === "lasso") {
      beginDrag(e, { kind: "region", shape: tool, pts: [p] });
    } else if (tool === "point") {
      setRegion({ kind: "point", points: [p] });
    } else if (tool === "line") {
      const last = linePts[linePts.length - 1];
      if (!last || dist(last, p) > 3 * px) setLineDraft({ tool, pts: [...linePts, p] });
    } else if (tool === "wall") {
      const s = snapPoint(p, walls, tol, start);
      if (start && dist(start, s.p) > 1e-6) void apply([addWall(start, s.p, wallKind)]);
      setStart(start && dist(start, s.p) <= 1e-6 ? null : s.p); // clicking the same point ends the chain
    } else if (tool === "opening") {
      const hit = snapOpening(p, built, tol, OPENING_DEFAULTS[openingType].width);
      if (hit) void apply([addOpening(hit.wall, hit.offset, openingType)]);
    } else if (tool === "comment") {
      // Clicked on an object: the comment pins to it and follows it.
      const objectId =
        (e.target instanceof Element && e.target.closest("[data-object]")?.getAttribute("data-object")) || null;
      const text = window.prompt(objectId ? `Comment on ${objectId}` : "Comment")?.trim();
      if (!text) return;
      const id = newId("c");
      void apply([
        { op: "add_annotation", annotation: { id, position: p, text, status: "open", object_id: objectId } },
      ]).then((ok) => ok && select({ kind: "annotation", id }));
    } else {
      // dimension, calibrate: two clicks
      const q = snapPoint(p, walls, tol).p;
      if (!start) {
        setStart(q);
        return;
      }
      setStart(null);
      if (tool === "dimension") void apply([{ op: "add_dimension", dimension: { id: newId("d"), a: start, b: q } }]);
      else setCalibration([start, q]);
    }
  }

  function onPointerMove(e: React.PointerEvent) {
    const p = planPoint(e);
    if (drag) {
      if (drag.kind === "pan") {
        const [dx, dy] = [(e.clientX - drag.client[0]) * px, (e.clientY - drag.client[1]) * px];
        setView({ ...drag.view, x: drag.view.x - dx, y: drag.view.y - dy });
        return;
      }
      if (drag.kind === "regionEdit") {
        setRegion(editRegion(drag.orig, drag.handle, drag.from, p));
        return;
      }
      if (drag.kind === "region") {
        const [first] = drag.pts;
        const last = drag.pts[drag.pts.length - 1];
        if (drag.shape === "box" && first) setDrag({ ...drag, pts: [first, p] });
        else if (last && dist(last, p) > 3 * px) setDrag({ ...drag, pts: [...drag.pts, p] });
        return;
      }
      dragOpsRef.current = dragOps(drag, p);
      preview(dragOpsRef.current);
      return;
    }
    if (tool === "line") {
      setCursor({ p, kind: "grid" });
    } else if (tool === "wall") {
      const s = snapPoint(p, walls, tol, start);
      setCursor(s);
      if (start && dist(start, s.p) > 1e-6) preview([addWall(start, s.p, wallKind)]);
    } else if (tool === "opening") {
      const hit = snapOpening(p, built, tol, OPENING_DEFAULTS[openingType].width);
      preview(hit ? [addOpening(hit.wall, hit.offset, openingType, "preview")] : null);
    } else if (tool === "dimension" || tool === "calibrate") {
      setCursor(snapPoint(p, walls, tol));
    }
  }

  function finishLine() {
    if (linePts.length >= 2) setRegion({ kind: "line", points: linePts });
    setLineDraft({ tool, pts: [] });
  }

  function onPointerUp() {
    if (drag?.kind === "regionEdit") {
      setDrag(null);
      return;
    }
    if (drag?.kind === "region") {
      setDrag(null);
      const [a, b] = drag.pts;
      if (drag.shape === "box" && a && b && Math.abs(a[0] - b[0]) > 1e-3 && Math.abs(a[1] - b[1]) > 1e-3)
        setRegion({ kind: "box", points: [a, b] });
      else if (drag.shape === "lasso" && drag.pts.length >= 3) setRegion({ kind: "lasso", points: drag.pts });
      return;
    }
    const ops = dragOpsRef.current;
    dragOpsRef.current = null;
    setDrag(null);
    if (ops) void apply(ops);
  }

  function dragOps(d: Exclude<Drag, { kind: "pan" | "region" | "regionEdit" }>, p: Vec2): Op[] | null {
    if (d.kind === "wall") {
      const [dx, dy] = sub(p, d.grab);
      return [moveWall(d.wall.id, [d.wall.a[0] + dx, d.wall.a[1] + dy], [d.wall.b[0] + dx, d.wall.b[1] + dy])];
    }
    if (d.kind === "end") {
      const others = walls.filter((w) => w.id !== d.wall.id);
      const fixed = d.end === "a" ? d.wall.b : d.wall.a;
      const q = snapPoint(p, others, tol, fixed).p;
      return [moveWall(d.wall.id, d.end === "a" ? q : null, d.end === "b" ? q : null)];
    }
    if (d.kind === "opening") {
      const { along, length } = project(p, d.wall.a, d.wall.b);
      const offset = +Math.min(Math.max(along - d.width / 2, 0), length - d.width).toFixed(3);
      return [updateOpening(d.id, { offset })];
    }
    if (!resolved) return null;
    const ops = transformObjects(resolved, d.ids, sub(p, d.grab));
    return ops.length ? ops : null;
  }

  const selectable = tool === "select";
  const selectedDim = selection?.kind === "dimension" ? selection.id : null;
  const wallById = new Map(walls.map((w) => [w.id, w]));
  const selectedWall = selection?.kind === "wall" ? wallById.get(selection.id) : undefined;

  function scene(r: ResolvedScene, ghostLayer: boolean) {
    const interactive = !ghostLayer;
    return (
      <g className={ghostLayer ? "ghost" : undefined} pointerEvents={interactive ? undefined : "none"}>
        {r.rooms.map(
          (room) =>
            room.polygon && (
              <path
                key={room.id}
                d={shapePath(room.polygon)}
                fillRule="evenodd"
                className={`room${room.auto ? " auto" : ""}${selection?.id === room.id ? " selected" : ""}`}
                onPointerDown={(e) => {
                  if (!interactive || !(tool === "select" || tool === "room") || e.button !== 0) return;
                  e.stopPropagation();
                  if (room.auto && tool === "room") {
                    const id = `room-${room.id}-${Date.now().toString(36)}`;
                    void apply([
                      {
                        op: "add_room",
                        room: { id, label: "Room", type: "other", seed: planPoint(e), style_id: null },
                      },
                    ]);
                    select({ kind: "room", id });
                  } else select({ kind: "room", id: room.id }); // an unnamed area is named in the inspector
                }}
              />
            ),
        )}
        {r.walls.map((g) => {
          const wall = r.scene.walls.find((w) => w.id === g.wall_id);
          return g.outline.map((s, i) => (
            <path
              key={`${g.wall_id}-${i}`}
              d={shapePath(s)}
              fillRule="evenodd"
              className={`wall ${wall?.kind ?? ""}${selection?.id === g.wall_id ? " selected" : ""}`}
              onPointerDown={(e) => {
                if (!interactive || !selectable || !wall || e.button !== 0) return;
                select({ kind: "wall", id: wall.id });
                beginDrag(e, { kind: "wall", wall, grab: planPoint(e) });
              }}
            />
          ));
        })}
        {r.scene.walls
          .filter((w) => w.kind === "boundary")
          .map((wall) => (
            <g key={wall.id} className={`boundary${selection?.id === wall.id ? " selected" : ""}`}>
              <line x1={wall.a[0]} y1={wall.a[1]} x2={wall.b[0]} y2={wall.b[1]} />
              <line
                className="boundary-hit"
                x1={wall.a[0]}
                y1={wall.a[1]}
                x2={wall.b[0]}
                y2={wall.b[1]}
                style={{ strokeWidth: 10 * px }}
                pointerEvents="stroke"
                onPointerDown={(e) => {
                  if (!interactive || !selectable || e.button !== 0) return;
                  select({ kind: "wall", id: wall.id });
                  beginDrag(e, { kind: "wall", wall, grab: planPoint(e) });
                }}
              />
            </g>
          ))}
        {r.openings.map((og) => {
          const o = r.scene.openings.find((x) => x.id === og.opening_id);
          const wall = r.scene.walls.find((w) => w.id === og.wall_id);
          const swing = og.swing && swingPaths(og.swing, dist(og.swing.hinge, og.a) < 1e-9 ? og.b : og.a);
          return (
            <g
              key={og.opening_id}
              className={`opening ${o?.type ?? ""}${selection?.id === og.opening_id ? " selected" : ""}`}
              onPointerDown={(e) => {
                if (!interactive || !selectable || !o || !wall || e.button !== 0) return;
                select({ kind: "opening", id: o.id });
                beginDrag(e, { kind: "opening", id: o.id, wall, width: o.width });
              }}
            >
              <line className="hit" x1={og.a[0]} y1={og.a[1]} x2={og.b[0]} y2={og.b[1]} />
              <line className="span" x1={og.a[0]} y1={og.a[1]} x2={og.b[0]} y2={og.b[1]} />
              {swing && (
                <>
                  <path className="swing" d={swing.arc} />
                  <line
                    className="leaf"
                    x1={swing.leaf[0][0]}
                    y1={swing.leaf[0][1]}
                    x2={swing.leaf[1][0]}
                    y2={swing.leaf[1][1]}
                  />
                </>
              )}
            </g>
          );
        })}
        <BuiltInSymbols
          r={r}
          selection={selection}
          onSelect={interactive && selectable ? (id) => select({ kind: "builtin", id }) : null}
        />
        {r.scene.objects.map((obj) => {
          const pose = r.poses[obj.id];
          if (!pose) return null;
          const symbol = itemFor(catalog, obj.asset_id ?? null, obj.category)?.symbol ?? undefined;
          const { w, d } = obj.dims;
          return (
            <g
              key={obj.id}
              transform={`translate(${pose.x} ${pose.y}) rotate(${pose.yaw})`}
              data-object={obj.id}
              className={`object${selection?.id === obj.id || picked.includes(obj.id) ? " selected" : ""}`}
              onPointerDown={(e) => {
                if (!interactive || !selectable || e.button !== 0) return;
                if (e.shiftKey) {
                  e.stopPropagation();
                  togglePick(obj.id);
                  return;
                }
                // Grabbing one of a group drags the whole group.
                const ids = picked.length > 1 && picked.includes(obj.id) ? picked : [obj.id];
                if (ids.length === 1) select({ kind: "object", id: obj.id });
                beginDrag(e, { kind: "object", ids, grab: planPoint(e) });
              }}
              onContextMenu={(e) => {
                if (!interactive || !selectable || !resolved) return;
                e.preventDefault();
                e.stopPropagation();
                const ids = picked.length > 1 && picked.includes(obj.id) ? picked : [obj.id];
                if (ids.length === 1) select({ kind: "object", id: obj.id });
                const what = ids.length > 1 ? `${ids.length} objects` : obj.category;
                const deg = Number(window.prompt(`Rotate ${what} clockwise by (°)`, "90"));
                // SVG y points down, so a positive turn is clockwise on screen.
                if (deg && Number.isFinite(deg)) void apply(transformObjects(resolved, ids, [0, 0], deg));
              }}
            >
              {symbol ? (
                <image
                  href={`${API}/${symbol}`}
                  x={-w / 2}
                  y={-d / 2}
                  width={w}
                  height={d}
                  preserveAspectRatio="none"
                />
              ) : (
                <>
                  <rect x={-w / 2} y={-d / 2} width={w} height={d} className="box" />
                  <text fontSize={10 * px} textAnchor="middle" dominantBaseline="middle">
                    {obj.category}
                  </text>
                </>
              )}
              <rect x={-w / 2} y={-d / 2} width={w} height={d} className="outline" />
            </g>
          );
        })}
        {showLights && (
          <LightSymbols
            r={r}
            selection={selection}
            onSelect={interactive && selectable ? (id) => select({ kind: "light", id }) : null}
          />
        )}
        {r.rooms.map(
          (room) =>
            room.polygon && (
              <text
                key={`label-${room.id}`}
                x={room.seed[0]}
                y={room.seed[1]}
                fontSize={12 * px}
                textAnchor="middle"
                className={`room-label${room.auto ? " auto" : ""}`}
              >
                <tspan x={room.seed[0]}>{room.label}</tspan>
                <tspan x={room.seed[0]} dy="1.2em" className="area">
                  {formatArea(room.area, units)}
                </tspan>
              </text>
            ),
        )}
      </g>
    );
  }

  const dims = legibleDimensions(
    [
      ...built.map((w): Dim => ({ a: w.a, b: w.b, offset: w.thickness / 2 + DIM_OFFSET_PX * px })),
      ...(resolved?.scene.dimensions ?? []).map(({ id, a, b }): Dim => ({ a, b, offset: 0, always: true, id })),
    ],
    px,
    undefined,
    units,
  );

  const offset = meta.underlayOffset ?? [0, 0];
  return (
    <div className="plan-canvas">
      <svg
        ref={svgRef}
        viewBox={`${view.x} ${view.y} ${view.w} ${view.h}`}
        className={`tool-${tool}`}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onPointerLeave={() => {
          if (!drag && tool !== "wall") preview(null);
        }}
        onDoubleClick={() => {
          if (tool === "line") finishLine();
        }}
        onContextMenu={(e) => {
          e.preventDefault();
          setStart(null);
          preview(null);
        }}
      >
        {underlay && (
          <image
            href={underlay.url}
            width={underlay.w * meta.metresPerPx}
            height={underlay.h * meta.metresPerPx}
            opacity={meta.underlayOpacity ?? 0.4}
            transform={`translate(${offset[0]} ${offset[1]}) rotate(${meta.underlayRotation ?? 0})`}
            pointerEvents="none"
          />
        )}
        {resolved && <g className={ghost ? "faded" : undefined}>{scene(resolved, false)}</g>}
        {ghost && scene(ghost, true)}

        <g className="dimensions" pointerEvents="none">
          {dims.map((dm, i) => {
            const id = dm.id;
            return (
              <g key={i} className={id !== undefined && selectedDim === id ? "selected" : undefined}>
                <line x1={dm.p[0]} y1={dm.p[1]} x2={dm.q[0]} y2={dm.q[1]} />
                {id !== undefined && selectable && (
                  <line
                    className="dim-hit"
                    x1={dm.p[0]}
                    y1={dm.p[1]}
                    x2={dm.q[0]}
                    y2={dm.q[1]}
                    style={{ strokeWidth: 10 * px }}
                    pointerEvents="stroke"
                    onPointerDown={(e) => {
                      e.stopPropagation();
                      select({ kind: "dimension", id });
                    }}
                  />
                )}
                <text
                  x={dm.mid[0]}
                  y={dm.mid[1]}
                  fontSize={10 * px}
                  textAnchor="middle"
                  dy={-3 * px}
                  transform={`rotate(${dm.angle} ${dm.mid[0]} ${dm.mid[1]})`}
                >
                  {dm.text}
                </text>
              </g>
            );
          })}
        </g>

        {selectedWall &&
          (["a", "b"] as const).map((end) => (
            <circle
              key={end}
              className="handle"
              cx={selectedWall[end][0]}
              cy={selectedWall[end][1]}
              r={6 * px}
              onPointerDown={(e) => beginDrag(e, { kind: "end", wall: selectedWall, end })}
            />
          ))}

        {(resolved?.warnings ?? []).map(
          (w, i) =>
            w.at && (
              <g
                key={i}
                className={`issue ${w.severity}${selection?.kind === "issue" && selection.id === String(i) ? " selected" : ""}`}
                transform={`translate(${w.at[0]} ${w.at[1]}) scale(${px})`}
                onPointerDown={(e) => {
                  e.stopPropagation();
                  select({ kind: "issue", id: String(i) });
                }}
              >
                <title>{w.message}</title>
                <circle r={9} />
                <text textAnchor="middle" dominantBaseline="central" fontSize={13}>
                  !
                </text>
              </g>
            ),
        )}

        {resolved?.scene.annotations.map((a, i) => {
          const pose = a.object_id ? resolved.poses[a.object_id] : undefined;
          const [x, y] = pose ? [pose.x, pose.y] : a.position;
          const selected = selection?.kind === "annotation" && selection.id === a.id;
          return (
            <g
              key={a.id}
              className={`comment ${a.status}${selected ? " selected" : ""}`}
              transform={`translate(${x} ${y}) scale(${px})`}
              onPointerDown={(e) => {
                e.stopPropagation();
                select({ kind: "annotation", id: a.id });
              }}
            >
              <title>{a.text}</title>
              <circle r={10} />
              <text textAnchor="middle" dominantBaseline="central" fontSize={12}>
                {i + 1}
              </text>
            </g>
          );
        })}

        <CalibrationLayer px={px} view={view} toPlan={planPoint} />
        {regionShape(proposal?.plan.region ?? region, px)}
        {region && !proposal && REGION_TOOLS.includes(tool) && (
          <g className="region-edit">
            <g
              onPointerDown={(e) =>
                beginDrag(e, { kind: "regionEdit", orig: region, from: planPoint(e), handle: null })
              }
            >
              {regionShape(region, px, "region-hit")}
            </g>
            {regionHandles(region).map((q, i) => (
              <circle
                key={i}
                className="handle"
                cx={q[0]}
                cy={q[1]}
                r={5 * px}
                onPointerDown={(e) => beginDrag(e, { kind: "regionEdit", orig: region, from: q, handle: i })}
              />
            ))}
          </g>
        )}
        {drag?.kind === "region" && regionShape({ kind: drag.shape, points: drag.pts }, px, "region draft-region")}
        {tool === "line" && linePts.length > 0 && cursor && (
          <polyline className="region draft-region" points={[...linePts, cursor.p].map((q) => q.join(",")).join(" ")} />
        )}
        {start && cursor && tool !== "wall" && (
          <line className="draft" x1={start[0]} y1={start[1]} x2={cursor.p[0]} y2={cursor.p[1]} />
        )}
        {tool === "wall" && start && cursor && dist(start, cursor.p) > 1e-6 && (
          <g className="dimensions" pointerEvents="none">
            <text x={cursor.p[0] + 10 * px} y={cursor.p[1] - 10 * px} fontSize={11 * px}>
              {formatLength(dist(start, cursor.p), units)} · {wallAngle(start, cursor.p)}° · Enter to type
            </text>
          </g>
        )}
        {cursor && (tool === "wall" || tool === "dimension" || tool === "calibrate") && (
          <circle className={`cursor ${cursor.kind}`} cx={cursor.p[0]} cy={cursor.p[1]} r={4 * px} />
        )}
      </svg>
      <button className="fit" onClick={fit} title="Fit the plan (F)">
        Fit
      </button>
      <label className="layer-toggle" title="Lighting layer">
        <input type="checkbox" checked={showLights} onChange={(e) => setShowLights(e.target.checked)} />
        Lights
      </label>
      {showLights && resolved && <LightLegend r={resolved} />}
      {calibration && (
        <form
          className="calibrate-dialog"
          onSubmit={(e) => {
            e.preventDefault();
            const value = Number(new FormData(e.currentTarget).get("length"));
            const drawn = dist(calibration[0], calibration[1]);
            const k = value / drawn;
            if (value > 0 && drawn > 0) {
              // Image and plan scale together about the origin: a vectorized draft stays on its image.
              const off = meta.underlayOffset;
              saveMeta({
                metresPerPx: meta.metresPerPx * k,
                ...(off && { underlayOffset: [off[0] * k, off[1] * k] }),
              });
              if (walls.length > 0 || (resolved?.scene.dimensions.length ?? 0) > 0)
                void apply([{ op: "scale_plan", factor: k }]);
            }
            setCalibration(null);
          }}
        >
          Real length of that line (m): <input name="length" type="number" step="0.01" min="0.01" autoFocus />
          <button type="submit">Scale image</button>
          <button type="button" onClick={() => setCalibration(null)}>
            Cancel
          </button>
        </form>
      )}
    </div>
  );
}

/** The region a prompt applies to, drawn over the plan. */
function regionShape(r: Region | null, px: number, cls = "region") {
  if (!r) return null;
  const pts = r.points.map((q) => q.join(",")).join(" ");
  const [a, b] = r.points;
  if (r.kind === "point" && a) return <circle className={cls} cx={a[0]} cy={a[1]} r={6 * px} />;
  if (r.kind === "line") return <polyline className={cls} points={pts} />;
  if (r.kind === "box" && a && b)
    return (
      <rect
        className={cls}
        x={Math.min(a[0], b[0])}
        y={Math.min(a[1], b[1])}
        width={Math.abs(a[0] - b[0])}
        height={Math.abs(a[1] - b[1])}
      />
    );
  return <polygon className={cls} points={pts} />;
}
