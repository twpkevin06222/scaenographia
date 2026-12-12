import type { ReactNode } from "react";
import { dist, newId, wallAngle, wallEnd } from "./plan";
import { moveWall, removeOp, updateBuiltIn, updateLight, updateOpening } from "./ops";
import type { BuiltInRun, Light } from "../types/scene";
import { BUILTIN_FAMILIES, LIGHT_KINDS, OPENING_TYPES, ROOM_TYPES, WALL_KINDS } from "./schema";
import { useDesign } from "./store";
import { formatArea, formatLength, inputUnit, useUnits } from "../lib/units";

/** A number input that sends its value when you press Enter or leave it. A `length` field is
 * stored in metres and shown in the chosen units. */
function NumberField(props: {
  label: string;
  value: number;
  step?: number;
  length?: boolean;
  onCommit: (v: number) => void;
}) {
  const units = useUnits((s) => s.units);
  const u = props.length ? inputUnit(units) : null;
  const shown = props.value / (u?.per ?? 1);
  return (
    <label className="field">
      {u ? `${props.label} (${u.label})` : props.label}
      <input
        key={`${props.value} ${units}`}
        type="number"
        step={u && units === "imperial" ? u.step : (props.step ?? 0.01)}
        defaultValue={+shown.toFixed(3)}
        onBlur={(e) => {
          const v = Number(e.currentTarget.value);
          if (Number.isFinite(v) && v !== +shown.toFixed(3)) props.onCommit(+(v * (u?.per ?? 1)).toFixed(6));
        }}
        onKeyDown={(e) => {
          if (e.key === "Enter") e.currentTarget.blur();
        }}
      />
    </label>
  );
}

function TextField(props: { label: string; value: string; onCommit: (v: string) => void }) {
  return (
    <label className="field">
      {props.label}
      <input
        key={props.value}
        defaultValue={props.value}
        onBlur={(e) => {
          const v = e.currentTarget.value.trim();
          if (v && v !== props.value) props.onCommit(v);
        }}
        onKeyDown={(e) => {
          if (e.key === "Enter") e.currentTarget.blur();
        }}
      />
    </label>
  );
}

/** Properties of the selected item; every change is an op. */
export function Inspector() {
  const { resolved, selection, picked, apply, select } = useDesign();
  const units = useUnits((s) => s.units);
  if (!resolved || !selection) return <p className="hint">Select a wall, opening, room, object or warning.</p>;
  const s = resolved.scene;
  const send = (op: Parameters<typeof apply>[0][number]) => void apply([op]);
  const unnamed = resolved.rooms.some((x) => x.id === selection.id && x.auto); // nothing to delete yet
  const remove = unnamed ? null : removeOp(selection.kind, selection.id);
  const del = remove && (
    <button className="danger" onClick={() => void apply([remove]).then((ok) => ok && select(null))} title="Delete">
      Delete
    </button>
  );
  let body: ReactNode = null;

  if (selection.kind === "wall") {
    const w = s.walls.find((x) => x.id === selection.id);
    if (!w) return null;
    body = (
      <>
        <label className="field">
          Kind
          <select
            value={w.kind}
            onChange={(e) => send({ op: "set_wall_kind", wall_id: w.id, kind: e.target.value as typeof w.kind })}
          >
            {WALL_KINDS.map((k) => (
              <option key={k}>{k}</option>
            ))}
          </select>
        </label>
        <NumberField
          label="Length"
          length
          value={dist(w.a, w.b)}
          onCommit={(length) => length > 0 && send(moveWall(w.id, null, wallEnd(w.a, length, wallAngle(w.a, w.b))))}
        />
        <NumberField
          label="Angle (°, counter-clockwise)"
          value={wallAngle(w.a, w.b)}
          step={15}
          onCommit={(deg) => send(moveWall(w.id, null, wallEnd(w.a, dist(w.a, w.b), deg)))}
        />
        <p className="hint">Both keep the wall's start point; walls joined at its far end do not follow.</p>
        <p>
          {formatLength(w.thickness, units)} thick, {formatLength(w.height, units)} high
        </p>
      </>
    );
  } else if (selection.kind === "opening") {
    const o = s.openings.find((x) => x.id === selection.id);
    if (!o) return null;
    body = (
      <>
        <label className="field">
          Type
          <select value={o.type} onChange={(e) => send(updateOpening(o.id, { type: e.target.value as typeof o.type }))}>
            {OPENING_TYPES.map((t) => (
              <option key={t}>{t}</option>
            ))}
          </select>
        </label>
        <NumberField label="Width" length value={o.width} onCommit={(width) => send(updateOpening(o.id, { width }))} />
        <NumberField
          label="Height"
          length
          value={o.height}
          onCommit={(height) => send(updateOpening(o.id, { height }))}
        />
        <NumberField label="Sill" length value={o.sill} onCommit={(sill) => send(updateOpening(o.id, { sill }))} />
        {o.type === "door" && (
          <div className="row">
            <button
              title="F"
              onClick={() => send(updateOpening(o.id, { hinge_side: o.hinge_side === "left" ? "right" : "left" }))}
            >
              Flip hinge
            </button>
            <button
              title="Shift+F"
              onClick={() => send(updateOpening(o.id, { opens: o.opens === "in" ? "out" : "in" }))}
            >
              Flip side
            </button>
          </div>
        )}
      </>
    );
  } else if (selection.kind === "room") {
    const r = s.rooms.find((x) => x.id === selection.id);
    const derived = resolved.rooms.find((x) => x.id === selection.id);
    if (!r && derived?.auto) {
      const seed = derived.seed;
      body = (
        <>
          <p>Unnamed area{derived.polygon ? `, ${formatArea(derived.area, units)}` : ""}</p>
          <TextField
            label="Name"
            value=""
            onCommit={(label) => {
              if (!label.trim()) return;
              const id = newId("room");
              void apply([
                { op: "add_room", room: { id, label: label.trim(), type: "other", seed, style_id: null } },
              ]).then((ok) => ok && select({ kind: "room", id }));
            }}
          />
        </>
      );
    } else if (!r) return null;
    else
      body = (
        <>
          <TextField
            label="Label"
            value={r.label}
            onCommit={(label) => send({ op: "rename_room", room_id: r.id, label })}
          />
          <label className="field">
            Type
            <select
              value={r.type}
              onChange={(e) => send({ op: "set_room_type", room_id: r.id, type: e.target.value as typeof r.type })}
            >
              {ROOM_TYPES.map((t) => (
                <option key={t}>{t}</option>
              ))}
            </select>
          </label>
          <p>{derived?.polygon ? formatArea(derived.area, units) : "Not enclosed by walls"}</p>
        </>
      );
  } else if (selection.kind === "object") {
    const o = s.objects.find((x) => x.id === selection.id);
    if (!o) return null;
    const yaw = o.anchor.kind === "wall" ? o.anchor.yaw_rel : o.anchor.yaw;
    const resize = (k: "w" | "d" | "h") => (v: number) =>
      v > 0 && send({ op: "resize_object", object_id: o.id, dims: { ...o.dims, [k]: v } });
    body = (
      <>
        <p>
          {o.category} in {o.anchor.room_id}
          {o.anchor.kind === "wall" ? ` against ${o.anchor.wall_id}` : ""}
        </p>
        {picked.length > 1 && (
          <p className="hint">
            {picked.length} objects selected: drag one to move them all, R / Shift+R turns the group 90° / 15°,
            right-click turns it by any angle.
          </p>
        )}
        <NumberField label="Width" length value={o.dims.w} onCommit={resize("w")} />
        <NumberField label="Depth" length value={o.dims.d} onCommit={resize("d")} />
        <NumberField label="Height" length value={o.dims.h} onCommit={resize("h")} />
        <NumberField
          label="Rotation (°)"
          value={yaw}
          step={15}
          onCommit={(v) => send({ op: "rotate_object", object_id: o.id, yaw: v })}
        />
      </>
    );
  } else if (selection.kind === "light") {
    const l = s.lights.find((x) => x.id === selection.id);
    const at = resolved.lights[selection.id];
    if (!l) return null;
    const update = (change: Parameters<typeof updateLight>[1]) => send(updateLight(l.id, change));
    body = (
      <>
        <label className="field">
          Kind
          <select value={l.kind} onChange={(e) => update({ kind: e.target.value as Light["kind"] })}>
            {LIGHT_KINDS.map((k) => (
              <option key={k}>{k}</option>
            ))}
          </select>
        </label>
        <NumberField
          label="Colour (K)"
          value={l.colour_temp_k}
          step={100}
          onCommit={(v) => update({ colour_temp_k: Math.round(v) })}
        />
        <NumberField label="Lumens" value={l.lumens} step={50} onCommit={(lumens) => update({ lumens })} />
        <NumberField label="Beam (°)" value={l.beam_deg} step={5} onCommit={(beam_deg) => update({ beam_deg })} />
        <NumberField label="Height" length value={at?.z ?? 0} onCommit={(height_m) => update({ height_m })} />
        {l.kind === "strip" && (
          <NumberField label="Length" length value={l.length_m} onCommit={(length_m) => update({ length_m })} />
        )}
        <p>
          in {l.anchor.room_id}
          {l.anchor.kind === "wall" ? ` on ${l.anchor.wall_id}` : ""}
          {at && <span className="swatch-inline" style={{ background: at.colour }} />}
        </p>
      </>
    );
  } else if (selection.kind === "builtin") {
    const b = s.builtins.find((x) => x.id === selection.id);
    if (!b) return null;
    const update = (change: Parameters<typeof updateBuiltIn>[1]) => send(updateBuiltIn(b.id, change));
    body = (
      <>
        <label className="field">
          Family
          <select value={b.family} onChange={(e) => update({ family: e.target.value as BuiltInRun["family"] })}>
            {BUILTIN_FAMILIES.map((k) => (
              <option key={k}>{k}</option>
            ))}
          </select>
        </label>
        <NumberField label="Start" length value={b.start_m} onCommit={(start_m) => update({ start_m })} />
        <NumberField
          label="Length"
          length
          value={b.length_m}
          step={0.05}
          onCommit={(length_m) => update({ length_m })}
        />
        {b.family === "kitchen" && (
          <label className="field">
            <input type="checkbox" checked={b.upper} onChange={(e) => update({ upper: e.target.checked })} /> Wall units
          </label>
        )}
        <p>
          in {b.room_id} on {b.wall_id}
        </p>
        <p>{b.modules.map((m) => `${m.kind} ${formatLength(m.width, units)}`).join(" · ")}</p>
      </>
    );
  } else if (selection.kind === "dimension") {
    const dm = s.dimensions.find((x) => x.id === selection.id);
    if (!dm) return null;
    body = <p>{formatLength(Math.hypot(dm.b[0] - dm.a[0], dm.b[1] - dm.a[1]), units)}</p>;
  } else if (selection.kind === "issue") {
    const w = resolved.warnings[Number(selection.id)];
    if (!w) return null;
    body = (
      <>
        <p className={w.severity}>{w.message}</p>
        <p>
          <code>{w.code}</code>
        </p>
        <div className="row">
          {w.ids.map((id) => (
            <button key={id} onClick={() => select(kindOf(id) ?? null)}>
              {id}
            </button>
          ))}
        </div>
      </>
    );

    function kindOf(id: string) {
      if (s.walls.some((x) => x.id === id)) return { kind: "wall" as const, id };
      if (s.openings.some((x) => x.id === id)) return { kind: "opening" as const, id };
      if (s.objects.some((x) => x.id === id)) return { kind: "object" as const, id };
      if (s.rooms.some((x) => x.id === id)) return { kind: "room" as const, id };
      if (s.lights.some((x) => x.id === id)) return { kind: "light" as const, id };
      if (s.builtins.some((x) => x.id === id)) return { kind: "builtin" as const, id };
      return undefined;
    }
  }

  return (
    <div className="inspector-panel">
      <strong>{selection.kind === "issue" ? "Warning" : selection.kind}</strong> <code>{selection.id}</code>
      {body}
      {del}
    </div>
  );
}
