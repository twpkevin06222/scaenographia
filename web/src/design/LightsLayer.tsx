/** The plan's lighting layer: a symbol per light at its resolved position, tinted by its colour
 * temperature, and a legend of the kinds in the scene with their counts. */
import type { ResolvedLight, ResolvedScene } from "../types/scene";
import type { Selection } from "./store";
import { formatLength, useUnits } from "../lib/units";

type Kind = ResolvedLight["kind"];
const LABEL: Record<Kind, string> = {
  downlight: "Downlight",
  pendant: "Pendant",
  wall: "Wall light",
  floor_lamp: "Floor lamp",
  table_lamp: "Table lamp",
  strip: "LED strip",
};
const R = 0.12; // symbol radius, metres

/** One symbol, centred on the origin, `s` metres per unit; a strip is `length` long along x. */
function Symbol({ kind, s, length = 0 }: { kind: Kind; s: number; length?: number }) {
  const r = R * s;
  switch (kind) {
    case "downlight":
      return (
        <>
          <circle r={r} />
          <line x1={-r * 0.7} y1={-r * 0.7} x2={r * 0.7} y2={r * 0.7} />
          <line x1={-r * 0.7} y1={r * 0.7} x2={r * 0.7} y2={-r * 0.7} />
        </>
      );
    case "pendant":
      return (
        <>
          <circle r={r * 1.3} />
          <circle r={r * 0.45} className="fill" />
        </>
      );
    case "wall":
      return <path d={`M ${-r} 0 A ${r} ${r} 0 0 0 ${r} 0 Z`} />;
    case "floor_lamp":
      return (
        <>
          <circle r={r * 1.2} />
          <circle r={r * 0.3} className="fill" />
          <line x1={0} y1={-r * 1.2} x2={0} y2={r * 1.2} />
        </>
      );
    case "table_lamp":
      return (
        <>
          <circle r={r} />
          <circle r={r * 0.3} className="fill" />
        </>
      );
    case "strip": {
      const half = Math.max(length / 2, r);
      return <rect x={-half} y={-r * 0.3} width={half * 2} height={r * 0.6} className="fill" />;
    }
  }
}

export function LightSymbols(props: {
  r: ResolvedScene;
  selection: Selection;
  onSelect: ((id: string) => void) | null;
}) {
  const { r, selection, onSelect } = props;
  const units = useUnits((s) => s.units);
  return (
    <g className="lights">
      {Object.entries(r.lights).map(([id, l]) => (
        <g
          key={id}
          transform={`translate(${l.x} ${l.y}) rotate(${l.yaw})`}
          className={`light ${l.kind}${selection?.kind === "light" && selection.id === id ? " selected" : ""}`}
          style={{ color: l.colour }}
          onPointerDown={
            onSelect
              ? (e) => {
                  if (e.button !== 0) return;
                  e.stopPropagation();
                  onSelect(id);
                }
              : undefined
          }
        >
          <title>{`${LABEL[l.kind]}: ${Math.round(l.lumens)} lm, ${formatLength(l.z, units)} high`}</title>
          <Symbol kind={l.kind} s={1} length={l.length_m} />
        </g>
      ))}
    </g>
  );
}

export function LightLegend({ r }: { r: ResolvedScene }) {
  const counts = new Map<Kind, number>();
  for (const l of Object.values(r.lights)) counts.set(l.kind, (counts.get(l.kind) ?? 0) + 1);
  if (!counts.size) return null;
  const lumens = Object.values(r.lights).reduce((a, l) => a + l.lumens, 0);
  return (
    <div className="light-legend">
      {[...counts].map(([kind, n]) => (
        <div key={kind}>
          <svg viewBox="-0.2 -0.2 0.4 0.4" width="18" height="18" className="lights">
            <g className={`light ${kind}`}>
              <Symbol kind={kind} s={1} length={0.3} />
            </g>
          </svg>
          {LABEL[kind]} × {n}
        </div>
      ))}
      <div className="hint">{Math.round(lumens).toLocaleString()} lm in all</div>
    </div>
  );
}
