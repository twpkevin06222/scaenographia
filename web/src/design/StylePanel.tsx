/** Styles and materials. House and room styles; swatches for the selected surface; and a look
 * read from reference photos (the local VLM describes it, the server maps it to materials) that
 * can be edited before it is applied. Every change is an op. */
import { useEffect, useState } from "react";
import { API, artifactUrl } from "../api";
import type { Material, Style, StyleSpec } from "../types/scene";
import * as api from "./api";
import { FINISHES, MATERIAL_KINDS, ROLES, type MappedStyle, type Op } from "./schema";
import { useDesign } from "./store";

function Swatch({ m, active, onClick }: { m: Material; active?: boolean; onClick?: () => void }) {
  const img = m.maps.base_color;
  return (
    <button
      className={`swatch${active ? " active" : ""}`}
      title={`${m.name} ${m.base_color}`}
      onClick={onClick}
      style={{
        background: img ? `center / cover url(${API}/${img})` : m.base_color,
      }}
    />
  );
}

const applyStyle = (style_id: string | null, scope: "house" | "room", room_id: string | null = null): Op => ({
  op: "apply_style",
  style_id,
  scope,
  room_id,
  surfaces: [],
});

export function StylePanel({ projectId }: { projectId: string }) {
  const { resolved: r, variantId, selection, apply, setError } = useDesign();
  const [library, setLibrary] = useState<Record<string, Material>>({});
  const [styles, setStyles] = useState<Record<string, Style>>({});
  const [refs, setRefs] = useState<{ id: string; path: string }[]>([]);
  const [picked, setPicked] = useState<string[]>([]);
  const [brief, setBrief] = useState("");
  const [spec, setSpec] = useState<StyleSpec | null>(null);
  const [mapped, setMapped] = useState<MappedStyle | null>(null);
  const [busy, setBusy] = useState("");

  useEffect(() => {
    api.loadMaterials().then(setLibrary, (e: unknown) => setError(`materials: ${String(e)}`));
    api.loadStyles().then(setStyles, (e: unknown) => setError(`styles: ${String(e)}`));
    api
      .listReferences(projectId)
      .then((rs) => setRefs(rs.flatMap(({ id, path }) => (id && path ? [{ id, path }] : []))))
      .catch(() => setRefs([]));
  }, [projectId, setError]);

  if (!r || !variantId) return null;
  const s = r.scene;
  const allStyles = { ...styles, ...Object.fromEntries(s.styles.map((x) => [x.id, x])) };
  const materials = { ...library, ...r.materials, ...Object.fromEntries(s.materials.map((m) => [m.id, m])) };
  const surface = selection?.surface;
  const resolvedSurface = surface ? r.surfaces[surface] : undefined;
  const roomId = selection?.kind === "room" ? selection.id : (resolvedSurface?.room_id ?? null);
  const room = s.rooms.find((x) => x.id === roomId);

  async function run<T>(label: string, f: () => Promise<T>): Promise<T | undefined> {
    setBusy(label);
    try {
      return await f();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      return undefined;
    } finally {
      setBusy("");
    }
  }

  async function readPhotos() {
    const got = await run("Reading the photos…", () => api.readStyle(projectId, picked, brief));
    if (got) {
      setSpec(got);
      setMapped(null);
    }
  }

  async function map() {
    if (!spec || !variantId) return;
    const got = await run("Matching materials…", () => api.mapStyle(projectId, variantId, spec));
    if (got) setMapped(got);
  }

  function applyMapped(scope: "house" | "room") {
    if (!mapped) return;
    const ops: Op[] = [
      ...mapped.new_materials.map((material): Op => ({ op: "add_material", material })),
      { op: "set_style", style: mapped.style },
      applyStyle(mapped.style.id, scope, scope === "room" ? roomId : null),
    ];
    void apply(ops);
  }

  const setRole = (i: number, change: Partial<StyleSpec["roles"][number]>) =>
    spec && setSpec({ ...spec, roles: spec.roles.map((x, j) => (j === i ? { ...x, ...change } : x)) });
  const styleOptions = Object.values(allStyles).map((x) => (
    <option key={x.id} value={x.id}>
      {x.name}
    </option>
  ));

  return (
    <div className="style-panel">
      <label className="field">
        House style
        <select value={s.house_style ?? ""} onChange={(e) => void apply([applyStyle(e.target.value || null, "house")])}>
          <option value="">Default</option>
          {styleOptions}
        </select>
      </label>
      {room && (
        <label className="field">
          {room.label} style
          <select
            value={room.style_id ?? ""}
            onChange={(e) => void apply([applyStyle(e.target.value || null, "room", room.id)])}
          >
            <option value="">As the house</option>
            {styleOptions}
          </select>
        </label>
      )}

      {surface && resolvedSurface && (
        <div className="surface">
          <p>
            <code>{surface}</code> {resolvedSurface.role ?? "no role"}, from {resolvedSurface.source}
          </p>
          <div className="swatches">
            {Object.values(materials).map((m) => (
              <Swatch
                key={m.id}
                m={m}
                active={m.id === resolvedSurface.material_id}
                onClick={() => void apply([{ op: "set_material", surface, material_id: m.id, material: null }])}
              />
            ))}
          </div>
          {s.surface_materials[surface] && (
            <button onClick={() => void apply([{ op: "set_material", surface, material_id: null, material: null }])}>
              Back to the style
            </button>
          )}
        </div>
      )}

      <h4>Style from photos</h4>
      <div className="refs">
        {refs.map((x) => (
          <img
            key={x.id}
            src={artifactUrl(projectId, x.path)}
            className={picked.includes(x.id) ? "attached" : ""}
            title="Click to use this photo"
            onClick={() => setPicked((p) => (p.includes(x.id) ? p.filter((y) => y !== x.id) : [...p, x.id]))}
          />
        ))}
      </div>
      <input
        placeholder="Brief (optional): warm, calm, oak…"
        value={brief}
        onChange={(e) => setBrief(e.target.value)}
      />
      <button disabled={!picked.length || !!busy} onClick={() => void readPhotos()}>
        {busy || "Read style"}
      </button>

      {spec && (
        <div className="spec">
          <input value={spec.name} onChange={(e) => setSpec({ ...spec, name: e.target.value })} />
          <div className="palette">
            {spec.palette.map((c, i) => (
              <span key={i} className="swatch" style={{ background: c }} title={c} />
            ))}
          </div>
          {spec.roles.map((x, i) => (
            <div key={i} className="row">
              <select value={x.role} onChange={(e) => setRole(i, { role: e.target.value as typeof x.role })}>
                {ROLES.map((v) => (
                  <option key={v}>{v}</option>
                ))}
              </select>
              <select value={x.kind} onChange={(e) => setRole(i, { kind: e.target.value as typeof x.kind })}>
                {MATERIAL_KINDS.map((v) => (
                  <option key={v}>{v}</option>
                ))}
              </select>
              <input type="color" value={x.colour} onChange={(e) => setRole(i, { colour: e.target.value })} />
              <select value={x.finish} onChange={(e) => setRole(i, { finish: e.target.value as typeof x.finish })}>
                {FINISHES.map((v) => (
                  <option key={v}>{v}</option>
                ))}
              </select>
              <button title="Remove" onClick={() => setSpec({ ...spec, roles: spec.roles.filter((_, j) => j !== i) })}>
                ×
              </button>
            </div>
          ))}
          {spec.mood.length + spec.furniture.length + spec.lighting.length > 0 && (
            <p className="hint">{[...spec.mood, ...spec.furniture, ...spec.lighting].join(" · ")}</p>
          )}
          <button disabled={!!busy} onClick={() => void map()}>
            Match materials
          </button>
        </div>
      )}

      {mapped && (
        <div className="mapped">
          {mapped.choices.map((c) => {
            const m = materials[c.material_id] ?? mapped.new_materials.find((x) => x.id === c.material_id);
            return (
              <div key={c.role} className="row">
                {m && <Swatch m={m} />}
                <span>
                  {c.role}: {m?.name ?? c.material_id}
                  {c.exact ? " (exact colour)" : ` (ΔE ${c.delta_e.toFixed(1)})`}
                </span>
              </div>
            );
          })}
          <div className="row">
            <button className="primary" onClick={() => applyMapped("house")}>
              Apply to house
            </button>
            {room && <button onClick={() => applyMapped("room")}>Apply to {room.label}</button>}
          </div>
        </div>
      )}
    </div>
  );
}
