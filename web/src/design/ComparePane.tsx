/** Compare mode: the variant being edited beside another one, as plans, 3D views or renders,
 * with the variant diff listed. Clicking a changed item selects it in both. */
import { useEffect, useState } from "react";
import { API } from "../api";
import type { ResolvedScene } from "../types/scene";
import { diffVariants, getResolved, type CatalogItem, type SceneDiff } from "./api";
import { RenderGallery } from "./RenderGallery";
import { useDesign, type Selection } from "./store";
import { View3D } from "./View3D";

type Kind = keyof SceneDiff;
const KINDS: [Kind, NonNullable<Selection>["kind"], string][] = [
  ["walls", "wall", "Walls"],
  ["openings", "opening", "Openings"],
  ["rooms", "room", "Rooms"],
  ["objects", "object", "Furniture"],
  ["annotations", "annotation", "Comments"],
];

export function ComparePane({ projectId, catalog }: { projectId: string; catalog: Record<string, CatalogItem> }) {
  const { variants, variantId, resolved, selection, select } = useDesign();
  const [otherId, setOtherId] = useState<string | null>(null);
  const [show, setShow] = useState<"2d" | "3d" | "renders">("2d");
  const [other, setOther] = useState<ResolvedScene | null>(null);
  const [diff, setDiff] = useState<SceneDiff | null>(null);
  const [error, setError] = useState<string | null>(null);
  const b = otherId ?? variants.find((v) => v.id !== variantId)?.id ?? null;
  const ops = (id: string | null) => variants.find((v) => v.id === id)?.ops.length ?? 0;
  const stamp = `${ops(variantId)}-${ops(b)}`; // refetch when either variant changes

  useEffect(() => {
    if (!variantId || !b) return;
    let live = true;
    Promise.all([getResolved(projectId, b), diffVariants(projectId, variantId, b)]).then(
      ([r, d]) => {
        if (!live) return;
        setOther(r);
        setDiff(d);
        setError(null);
      },
      (e: unknown) => {
        if (live) setError(String(e));
      },
    );
    return () => {
      live = false;
    };
  }, [projectId, variantId, b, stamp]);

  if (!variantId) return <div className="compare empty">No variant to compare.</div>;
  if (!b) return <div className="compare empty">Make a second variant (Duplicate) to compare.</div>;
  const name = (id: string) => variants.find((v) => v.id === id)?.name ?? id;
  const both = [resolved, other].flatMap((r) => (r ? [r] : []));
  const label = (kind: Kind, id: string) => {
    if (kind === "objects") {
      const o = both.flatMap((r) => r.scene.objects).find((x) => x.id === id);
      return o ? `${o.category.replaceAll("_", " ")} (${id})` : id;
    }
    if (kind === "rooms") return both.flatMap((r) => r.rooms).find((x) => x.id === id)?.label ?? id;
    if (kind === "annotations") return both.flatMap((r) => r.scene.annotations).find((x) => x.id === id)?.text ?? id;
    return id;
  };
  const sides = [
    { id: variantId, r: resolved },
    { id: b, r: other },
  ];

  return (
    <div className="compare">
      <div className="toolbar">
        <span>
          {name(variantId)} vs{" "}
          <select value={b} onChange={(e) => setOtherId(e.target.value)} title="Compare with">
            {variants
              .filter((v) => v.id !== variantId)
              .map((v) => (
                <option key={v.id} value={v.id}>
                  {v.name}
                </option>
              ))}
          </select>
        </span>
        <span className="sep" />
        {(["2d", "3d", "renders"] as const).map((s) => (
          <button key={s} className={show === s ? "active" : ""} onClick={() => setShow(s)}>
            {s === "2d" ? "Plans" : s === "3d" ? "3D" : "Renders"}
          </button>
        ))}
        {error && <span className="error">{error}</span>}
      </div>
      <div className="compare-sides">
        {sides.map(({ id, r }) => (
          <section key={id}>
            <h3>{name(id)}</h3>
            {show === "2d" && (
              <img
                className="sheet"
                src={`${API}/projects/${projectId}/variants/${id}/space-plan/1.svg?rev=${ops(id)}`}
                alt={`${name(id)} furniture plan`}
              />
            )}
            {show === "3d" &&
              r &&
              (id === variantId ? (
                <View3D projectId={projectId} catalog={catalog} />
              ) : (
                <View3D projectId={projectId} catalog={catalog} fixed={{ id, resolved: r }} />
              ))}
            {show === "renders" && <RenderGallery projectId={projectId} variantId={id} />}
          </section>
        ))}
      </div>
      {diff && (
        <div className="compare-diff">
          <h3>What {name(b)} changes</h3>
          {KINDS.every(([k]) => !diff[k].added.length && !diff[k].removed.length && !diff[k].changed.length) && (
            <p className="hint">No differences.</p>
          )}
          {KINDS.map(([k, kind, title]) =>
            (["added", "removed", "changed"] as const).map(
              (how) =>
                diff[k][how].length > 0 && (
                  <div key={`${k}-${how}`}>
                    <h4>
                      {title} {how}
                    </h4>
                    <ul className="warnings">
                      {diff[k][how].map((id) => (
                        <li
                          key={id}
                          className={`${how}${selection?.id === id ? " selected" : ""}`}
                          onClick={() => select({ kind, id })}
                        >
                          {label(k, id)}
                        </li>
                      ))}
                    </ul>
                  </div>
                ),
            ),
          )}
        </div>
      )}
    </div>
  );
}
