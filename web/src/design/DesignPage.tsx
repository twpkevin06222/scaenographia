import { Fragment, useEffect, useRef, useState } from "react";
import { API } from "../api";
import { loadMeta, saveMeta, type MetaPatch, type ProjectMeta } from "../meta";
import * as api from "./api";
import "./design.css";
import { CalibrationPanel } from "./CalibrationPanel";
import { ComparePane } from "./ComparePane";
import { Inspector } from "./Inspector";
import { removeOp, updateOpening } from "./ops";
import { newId, transformObjects } from "./plan";
import { PlanCanvas } from "./PlanCanvas";
import { PromptPanel } from "./PromptPanel";
import { StylePanel } from "./StylePanel";
import { WALL_KINDS, type Op } from "./schema";
import { useDesign, type OpeningType, type Tool } from "./store";
import { Menu } from "./Menu";
import { RenderGallery } from "./RenderGallery";
import { SceneList } from "./SceneList";
import { View3D } from "./View3D";
import { formatLength, useUnits } from "../lib/units";

const TOOLS: [Tool | OpeningType, string, string][] = [
  ["select", "Select / move", "V"],
  ["wall", "Wall", "W"],
  ["door", "Door", "D"],
  ["window", "Window", "N"],
  ["sliding", "Sliding door", ""],
  ["pocket", "Pocket door", ""],
  ["archway", "Archway", ""],
  ["room", "Room label", "M"],
  ["dimension", "Dimension", "L"],
  ["calibrate", "Calibrate image", ""],
  ["box", "Box", "B"],
  ["lasso", "Lasso", "G"],
  ["line", "Line", "K"],
  ["point", "Point", "P"],
  ["comment", "Comment", "C"],
];
type ToolId = Tool | OpeningType;
const toolOf = (t: ToolId) => TOOLS.find(([id]) => id === t) ?? [t, t, ""];
/** Toolbar order; [group, members] entries collapse into a dropdown. */
const TOOLBAR: (ToolId | [string, ToolId[]])[] = [
  "select",
  "wall",
  ["Openings", ["door", "window", "sliding", "pocket", "archway"]],
  "room",
  "dimension",
  "calibrate",
  ["Region", ["box", "lasso", "line", "point"]],
  "comment",
];
const KEYS: Record<string, Tool | OpeningType> = {
  v: "select",
  w: "wall",
  d: "door",
  n: "window",
  m: "room",
  l: "dimension",
  b: "box",
  g: "lasso",
  k: "line",
  p: "point",
  c: "comment",
};
const isOpening = (t: string): t is OpeningType => ["door", "sliding", "pocket", "window", "archway"].includes(t);

/** 2D design editor: a variant's resolved plan, edited only through ops. */
export function DesignPage({ projectId }: { projectId: string }) {
  const d = useDesign();
  const { units, setUnits } = useUnits();
  const [meta, setMeta] = useState<ProjectMeta | null>(null);
  const [catalog, setCatalog] = useState<Record<string, api.CatalogItem>>({});
  const [refs, setRefs] = useState<api.Ref[]>([]);
  const [sideOpen, setSideOpen] = useState(true);
  const [layout, setLayout] = useState<"2d" | "split" | "3d" | "renders" | "compare">("2d");
  const [tidied, setTidied] = useState<{ note: string; open: api.Unresolved[] } | null>(null);

  const reloadCatalog = () =>
    void api
      .loadCatalog()
      .then(setCatalog)
      .catch(() => setCatalog({})); // objects fall back to labelled boxes

  useEffect(() => {
    void d.init(projectId);
    loadMeta(projectId)
      .then(setMeta)
      .catch((e: unknown) => d.setError(String(e)));
    reloadCatalog();
    api
      .listReferences(projectId)
      .then((rs) => setRefs(rs.flatMap(({ id, path }) => (id && path ? [{ id, path }] : []))))
      .catch(() => setRefs([]));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [projectId]);

  const patchMeta = (patch: MetaPatch) => {
    if (meta) setMeta({ ...meta, ...patch }); // show it at once; the server copy follows
    saveMeta(projectId, patch)
      .then(setMeta)
      .catch((e: unknown) => d.setError(`settings not saved: ${String(e)}`));
  };

  // shortcut: lines drawn before dimension lines joined the op log sit in the project settings; they
  // move into whichever variant opens first. Drop this once no project has meta.dimensions left.
  const legacyDims = meta?.dimensions;
  const migrating = useRef(false); // once: resolved changes while the ops save
  useEffect(() => {
    if (!legacyDims?.length || !d.variantId || !d.resolved || migrating.current) return;
    migrating.current = true;
    const ops = legacyDims.map(([a, b]): Op => ({ op: "add_dimension", dimension: { id: newId("d"), a, b } }));
    void d.apply(ops).then((ok) => ok && patchMeta({ dimensions: [] }));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [legacyDims, d.variantId, d.resolved]);

  const activeTool = d.tool === "opening" ? d.openingType : d.tool;
  const boundary = d.tool === "wall" && d.wallKind === "boundary";
  const pick = (t: Tool | OpeningType) => {
    if (isOpening(t)) d.setOpeningType(t);
    else d.setTool(t);
    if (t === "wall" && d.wallKind === "boundary") d.setWallKind("partition"); // Wall draws built walls
  };

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target;
      if (t instanceof HTMLInputElement || t instanceof HTMLSelectElement || t instanceof HTMLTextAreaElement) return;
      if (document.pointerLockElement) return; // walking in the 3D view: WASD moves, not tools
      const s = useDesign.getState();
      const mod = e.ctrlKey || e.metaKey;
      const k = e.key.toLowerCase();
      const sel = s.selection;
      const scene = s.resolved?.scene;
      if (mod && (k === "y" || (k === "z" && e.shiftKey))) {
        e.preventDefault();
        void s.redo();
      } else if (mod && k === "z") {
        e.preventDefault();
        void s.undo();
      } else if (mod) {
        return;
      } else if (e.key === "Escape") {
        s.select(null);
        if (s.proposal) s.propose(null);
      } else if ((e.key === "Delete" || e.key === "Backspace") && sel) {
        const ids = sel.kind === "object" && s.picked.length > 1 ? s.picked : [sel.id];
        const ops = ids.flatMap((id) => removeOp(sel.kind, id) ?? []);
        if (ops.length) void s.apply(ops).then((ok) => ok && s.select(null));
      } else if (k === "r" && sel?.kind === "object" && s.resolved) {
        // A group turns about its joint centre, so a table and its chairs stay set.
        const ids = s.picked.length > 1 ? s.picked : [sel.id];
        const ops = transformObjects(s.resolved, ids, [0, 0], e.shiftKey ? 15 : 90);
        if (ops.length) void s.apply(ops);
      } else if (k === "f" && sel?.kind === "opening" && scene) {
        const o = scene.openings.find((x) => x.id === sel.id);
        if (!o) return;
        const change = e.shiftKey
          ? { opens: o.opens === "in" ? ("out" as const) : ("in" as const) }
          : { hinge_side: o.hinge_side === "left" ? ("right" as const) : ("left" as const) };
        void s.apply([updateOpening(o.id, change)]);
      } else if (KEYS[k]) {
        pick(KEYS[k]);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const variant = d.variants.find((v) => v.id === d.variantId);

  async function startBase(from: "plan" | "empty") {
    try {
      await api.createBase(projectId, from);
      const v = await api.createVariant(projectId, "Option A");
      await d.refreshVariants();
      await d.selectVariant(v.id);
    } catch (e) {
      d.setError(String(e));
    }
  }

  async function variantAction(action: "new" | "duplicate" | "rename" | "delete") {
    try {
      if (action === "delete") {
        if (!variant || !confirm(`Delete variant "${variant.name}"? Its ops are lost.`)) return;
        await api.deleteVariant(projectId, variant.id);
        await d.init(projectId);
        return;
      }
      const name = prompt(
        "Variant name",
        action === "rename" ? variant?.name : action === "duplicate" ? `${variant?.name ?? ""} (copy)` : "",
      )?.trim();
      if (!name) return;
      let id = variant?.id;
      if (action === "new") id = (await api.createVariant(projectId, name)).id;
      else if (action === "duplicate" && variant) id = (await api.duplicateVariant(projectId, variant.id, name)).id;
      else if (variant) await api.renameVariant(projectId, variant.id, name);
      await d.refreshVariants();
      if (id && id !== d.variantId) await d.selectVariant(id);
    } catch (e) {
      d.setError(String(e));
    }
  }

  const scene = d.resolved?.scene;
  return (
    <div className="design">
      <header className="toolbar">
        <a className="home-link" href={`#/p/${projectId}`} title="Back to the project">
          <img src="/images/logo.png" alt="" />
          <span>← Project</span>
        </a>
        <select
          value={d.variantId ?? ""}
          onChange={(e) => void d.selectVariant(e.target.value)}
          disabled={d.variants.length === 0}
          title="Variant"
        >
          {d.variants.map((v) => (
            <option key={v.id} value={v.id}>
              {v.name} ({v.ops.length} ops)
            </option>
          ))}
        </select>
        <Menu label="Variant" title="New, duplicate, rename or delete a variant">
          <button role="menuitem" onClick={() => void variantAction("new")} disabled={d.bases.length === 0}>
            New
          </button>
          <button role="menuitem" onClick={() => void variantAction("duplicate")} disabled={!variant}>
            Duplicate
          </button>
          <button role="menuitem" onClick={() => void variantAction("rename")} disabled={!variant}>
            Rename
          </button>
          <button role="menuitem" onClick={() => void variantAction("delete")} disabled={!variant}>
            Delete
          </button>
        </Menu>
        <Menu label="Export" disabled={!variant}>
          <a
            className="button"
            role="menuitem"
            href={`${API}/projects/${projectId}/variants/${variant?.id ?? ""}/export.dxf`}
            download
          >
            DXF
          </a>
          <a
            className="button"
            role="menuitem"
            href={`${API}/projects/${projectId}/variants/${variant?.id ?? ""}/export.glb`}
            download
          >
            glTF
          </a>
          <a
            className="button"
            role="menuitem"
            href={`${API}/projects/${projectId}/variants/${variant?.id ?? ""}/space-plan.pdf`}
            download
          >
            Space plan PDF
          </a>
          <a
            className="button"
            role="menuitem"
            href={`${API}/projects/${projectId}/variants/${variant?.id ?? ""}/review.zip`}
            download
            title="Space plan, renders and comments as one folder that opens offline"
          >
            Review bundle
          </a>
        </Menu>
        <span className="sep" />
        <button onClick={() => void d.undo()} disabled={!variant || variant.ops.length === 0} title="Ctrl+Z">
          Undo
        </button>
        <button onClick={() => void d.redo()} disabled={!variant} title="Ctrl+Shift+Z">
          Redo
        </button>
        <span className="sep" />
        {TOOLBAR.map((entry) => {
          if (typeof entry === "string") {
            const [t, label, key] = toolOf(entry);
            const button = (
              <button
                key={t}
                className={activeTool === t && !boundary ? "active" : ""}
                title={key ? `${label} (${key})` : label}
                onClick={() => pick(t)}
              >
                {label}
              </button>
            );
            if (t !== "wall") return button;
            return (
              <Fragment key={t}>
                {button}
                <button
                  className={boundary ? "active" : ""}
                  title="Boundary: a dashed line that splits an open-plan area into rooms you can name; not built"
                  onClick={() => {
                    d.setTool("wall");
                    d.setWallKind("boundary");
                  }}
                >
                  Boundary
                </button>
              </Fragment>
            );
          }
          const [group, members] = entry;
          const current = members.map(toolOf).find(([t]) => t === activeTool);
          return (
            <Menu key={group} label={current?.[1] ?? group} active={!!current}>
              {members.map(toolOf).map(([t, label, key]) => (
                <button key={t} role="menuitem" className={activeTool === t ? "active" : ""} onClick={() => pick(t)}>
                  {label}
                  {key && <kbd>{key}</kbd>}
                </button>
              ))}
            </Menu>
          );
        })}
        {d.tool === "wall" && !boundary && (
          <select
            value={d.wallKind}
            onChange={(e) => d.setWallKind(e.target.value as typeof d.wallKind)}
            title="Wall kind"
          >
            {WALL_KINDS.filter((k) => k !== "boundary").map((k) => (
              <option key={k}>{k}</option>
            ))}
          </select>
        )}
        <span className="sep" />
        {(["2d", "split", "3d", "renders", "compare"] as const).map((l) => (
          <button key={l} className={layout === l ? "active" : ""} onClick={() => setLayout(l)}>
            {{ "2d": "2D", split: "Split", "3d": "3D", renders: "Renders", compare: "Compare" }[l]}
          </button>
        ))}
        {d.busy && <span className="hint">saving…</span>}
      </header>
      {d.error && (
        <p className="error" onClick={() => d.setError(null)} title="Click to dismiss">
          {d.error}
        </p>
      )}
      <div className="design-body">
        {d.bases.length === 0 ? (
          <div className="empty">
            <p>This project has no design base yet.</p>
            <button className="primary" onClick={() => void startBase("plan")}>
              Start from the current plan
            </button>
            <button onClick={() => void startBase("empty")}>Start empty</button>
          </div>
        ) : (
          <>
            {layout === "renders" && <RenderGallery projectId={projectId} />}
            {layout === "compare" && <ComparePane projectId={projectId} catalog={catalog} />}
            {meta && (layout === "2d" || layout === "split") && (
              <PlanCanvas projectId={projectId} meta={meta} saveMeta={patchMeta} catalog={catalog} />
            )}
            {(layout === "3d" || layout === "split") && <View3D projectId={projectId} catalog={catalog} />}
          </>
        )}
        {scene && (layout === "2d" || layout === "split") && (
          <div
            className="north"
            title={`North: ${scene.north_deg}° from plan up`}
            style={{ transform: `rotate(${scene.north_deg}deg)` }}
          >
            <svg viewBox="-12 -16 24 32" width="28" height="36">
              <path d="M0 -14 L8 10 L0 5 L-8 10 Z" />
              <text y="15" textAnchor="middle" fontSize="7">
                N
              </text>
            </svg>
          </div>
        )}
        <aside className={`side${sideOpen ? "" : " collapsed"}`}>
          <button
            className="side-toggle"
            onClick={() => setSideOpen((o) => !o)}
            title={sideOpen ? "Hide the side panel" : "Show the side panel"}
            aria-expanded={sideOpen}
          >
            {sideOpen ? "Hide ›" : "‹"}
          </button>
          <div className="field unit-row">
            <h3>Units</h3>
            <button
              className={`unit-switch ${units}`}
              role="switch"
              aria-checked={units === "imperial"}
              aria-label="Imperial units"
              title={
                units === "metric"
                  ? "Metric: metres. Click for feet and inches"
                  : "Imperial: feet and inches. Click for metres"
              }
              onClick={() => setUnits(units === "metric" ? "imperial" : "metric")}
            >
              <span className="thumb" />
              <span>m</span>
              <span>ft</span>
            </button>
          </div>
          {d.variantId && (
            <section>
              <h3>Prompt</h3>
              <PromptPanel
                projectId={projectId}
                catalog={catalog}
                onCatalogChange={reloadCatalog}
                refs={refs}
                setRefs={setRefs}
              />
            </section>
          )}
          <section>
            <h3>Selection</h3>
            <Inspector />
          </section>
          <section>
            <h3>Scene items</h3>
            <SceneList />
          </section>
          {d.variantId && (
            <section>
              <h3>Style</h3>
              <StylePanel projectId={projectId} refs={refs} />
            </section>
          )}
          {scene && (
            <section>
              <h3>Comments ({scene.annotations.filter((a) => a.status === "open").length} open)</h3>
              {scene.annotations.length === 0 && (
                <p className="hint">Use Comment (C) and click the plan or an object.</p>
              )}
              <ol className="comments">
                {scene.annotations.map((a) => (
                  <li
                    key={a.id}
                    className={`${a.status}${d.selection?.kind === "annotation" && d.selection.id === a.id ? " selected" : ""}`}
                    onClick={() => d.select({ kind: "annotation", id: a.id })}
                  >
                    {a.text}
                    {a.object_id && <span className="hint"> · on {a.object_id}</span>}{" "}
                    <button
                      onClick={(e) => {
                        e.stopPropagation();
                        void d.apply([
                          {
                            op: "update_annotation",
                            annotation_id: a.id,
                            position: null,
                            text: null,
                            status: a.status === "open" ? "resolved" : "open",
                          },
                        ]);
                      }}
                    >
                      {a.status === "open" ? "Resolve" : "Reopen"}
                    </button>
                  </li>
                ))}
              </ol>
            </section>
          )}
          {d.bases.length > 0 && (
            <section>
              <h3>Check against the built house</h3>
              <CalibrationPanel projectId={projectId} />
            </section>
          )}
          <details>
            <summary>
              <h3>Warnings ({d.resolved?.warnings.length ?? 0})</h3>
            </summary>
            {d.variantId && d.resolved?.warnings.some((w) => w.code === "room_seed_outside") && (
              <button
                title="Close the small gaps a drafted plan leaves between walls, as one undoable step"
                onClick={() => {
                  const variantId = d.variantId;
                  if (!variantId) return;
                  void (async () => {
                    const t = await api.tidyWalls(projectId, variantId);
                    const ok = t.op ? await d.apply([t.op]) : true;
                    if (!ok) return;
                    const note = t.op
                      ? `Tidied ${t.op.walls.length} walls, removed ${t.op.removed.length} stray pieces.`
                      : "Nothing left to tidy.";
                    setTidied({ note, open: t.unresolved });
                  })();
                }}
              >
                Tidy walls
              </button>
            )}
            {tidied && (
              <div className="tidied">
                <p>
                  {tidied.note}
                  {tidied.open.length > 0 &&
                    ` ${tidied.open.length} wall ends are still near another wall but not joined; drag them together:`}
                </p>
                <ul>
                  {tidied.open.map((u, i) => (
                    <li key={i} onClick={() => d.select({ kind: "wall", id: u.wall_id })}>
                      {u.wall_id}: {units === "metric" ? `${(u.gap * 100).toFixed(0)} cm` : formatLength(u.gap, units)}{" "}
                      gap
                    </li>
                  ))}
                </ul>
              </div>
            )}
            <ul className="warnings">
              {(d.resolved?.warnings ?? []).map((w, i) => (
                <li
                  key={i}
                  className={`${w.severity}${d.selection?.kind === "issue" && d.selection.id === String(i) ? " selected" : ""}`}
                  onClick={() => d.select({ kind: "issue", id: String(i) })}
                >
                  {w.message}
                </li>
              ))}
            </ul>
          </details>
          {scene && (
            <section>
              <h3>Plan</h3>
              <label className="field">
                North (° from plan up)
                <input
                  key={scene.north_deg}
                  type="number"
                  step={1}
                  defaultValue={scene.north_deg}
                  onBlur={(e) => {
                    const deg = Number(e.currentTarget.value);
                    if (Number.isFinite(deg) && deg !== scene.north_deg) void d.apply([{ op: "set_north", deg }]);
                  }}
                />
              </label>
            </section>
          )}
          {meta?.floorplan && (
            <section>
              <h3>Plan image</h3>
              <label className="field">
                Opacity
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.05}
                  value={meta.underlayOpacity ?? 0.4}
                  onChange={(e) => patchMeta({ underlayOpacity: Number(e.target.value) })}
                />
              </label>
              <label className="field">
                Rotation (°)
                <input
                  type="number"
                  step={0.5}
                  value={meta.underlayRotation ?? 0}
                  onChange={(e) => patchMeta({ underlayRotation: Number(e.target.value) })}
                />
              </label>
              {(["x", "y"] as const).map((axis, i) => (
                <label className="field" key={axis}>
                  Offset {axis} (m)
                  <input
                    type="number"
                    step={0.01}
                    value={(meta.underlayOffset ?? [0, 0])[i]}
                    onChange={(e) => {
                      const off: [number, number] = [...(meta.underlayOffset ?? [0, 0])];
                      off[i] = Number(e.target.value);
                      patchMeta({ underlayOffset: off });
                    }}
                  />
                </label>
              ))}
              <p className="hint">
                Scale: {(meta.metresPerPx * 1000).toFixed(2)} mm/px. Use “Calibrate image” and draw over a known length.
              </p>
            </section>
          )}
          {scene && scene.dimensions.length > 0 && (
            <section>
              <h3>Dimension lines</h3>
              <ul className="warnings">
                {scene.dimensions.map(({ id, a, b }) => (
                  <li
                    key={id}
                    className={d.selection?.kind === "dimension" && d.selection.id === id ? "selected" : undefined}
                    onClick={() => d.select({ kind: "dimension", id })}
                  >
                    {formatLength(Math.hypot(b[0] - a[0], b[1] - a[1]), units)}{" "}
                    <button
                      onClick={(e) => {
                        e.stopPropagation();
                        void d.apply([{ op: "remove_dimension", dimension_id: id }]).then((ok) => ok && d.select(null));
                      }}
                    >
                      ×
                    </button>
                  </li>
                ))}
              </ul>
            </section>
          )}
        </aside>
      </div>
    </div>
  );
}
