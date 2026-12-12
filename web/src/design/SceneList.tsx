import { dist } from "./plan";
import { formatArea, formatLength, useUnits } from "../lib/units";
import { useDesign, type Selection } from "./store";

type Row = { kind: NonNullable<Selection>["kind"]; id: string; text: string };

/** Every item in the scene, grouped by kind, as one dropdown; picking one selects it, which
 * highlights it in 2D and 3D. */
export function SceneList() {
  const { resolved, selection, select } = useDesign();
  const units = useUnits((s) => s.units);
  if (!resolved) return null;
  const s = resolved.scene;
  const label = new Map(s.rooms.map((r) => [r.id, r.label]));
  const groups: [string, Row[]][] = [
    [
      "Rooms",
      resolved.rooms.map((r) => ({
        kind: "room",
        id: r.id,
        text: `${r.auto ? "Unnamed area" : (label.get(r.id) ?? r.id)}${r.polygon ? ` · ${formatArea(r.area, units)}` : ""}`,
      })),
    ],
    [
      "Walls",
      s.walls.map((w) => ({ kind: "wall", id: w.id, text: `${w.kind} · ${formatLength(dist(w.a, w.b), units)}` })),
    ],
    [
      "Openings",
      s.openings.map((o) => ({ kind: "opening", id: o.id, text: `${o.type} · ${formatLength(o.width, units)}` })),
    ],
    ["Objects", s.objects.map((o) => ({ kind: "object", id: o.id, text: o.category }))],
    ["Built-ins", s.builtins.map((b) => ({ kind: "builtin", id: b.id, text: b.family }))],
    ["Lights", s.lights.map((l) => ({ kind: "light", id: l.id, text: l.kind }))],
  ];
  const current = selection ? `${selection.kind}:${selection.id}` : "";
  const all = groups.flatMap(([, rows]) => rows);
  return (
    <select
      className="scene-list"
      value={all.some((r) => `${r.kind}:${r.id}` === current) ? current : ""}
      onChange={(e) => {
        const r = all.find((x) => `${x.kind}:${x.id}` === e.target.value);
        if (r) select({ kind: r.kind, id: r.id });
      }}
    >
      <option value="">Pick an item to highlight…</option>
      {groups
        .filter(([, rows]) => rows.length > 0)
        .map(([name, rows]) => (
          <optgroup key={name} label={`${name} (${rows.length})`}>
            {rows.map((r) => (
              <option key={r.id} value={`${r.kind}:${r.id}`}>
                {r.text} ({r.id})
              </option>
            ))}
          </optgroup>
        ))}
    </select>
  );
}
