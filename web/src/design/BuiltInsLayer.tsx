/** Built-in runs on the plan: each module's outline and symbol, as resolved in Python (no geometry
 * here). Wall units hang above the worktop, so they are dashed. */
import type { ResolvedScene } from "../types/scene";
import type { Selection } from "./store";

const path = (line: [number, number][]) => line.map(([x, y], i) => `${i ? "L" : "M"} ${x} ${y}`).join(" ");

export function BuiltInSymbols(props: {
  r: ResolvedScene;
  selection: Selection | null;
  onSelect: ((id: string) => void) | null;
}) {
  const { r, selection, onSelect } = props;
  return (
    <g className="builtins">
      {Object.entries(r.builtins).map(([id, b]) => (
        <g
          key={id}
          className={`builtin${selection?.kind === "builtin" && selection.id === id ? " selected" : ""}`}
          onPointerDown={(e) => {
            if (!onSelect || e.button !== 0) return;
            e.stopPropagation();
            onSelect(id);
          }}
        >
          {b.modules.map((m, i) => (
            <path key={i} className={m.z > 0 ? "upper" : "base"} d={m.symbol.map(path).join(" ")} />
          ))}
        </g>
      ))}
    </g>
  );
}
