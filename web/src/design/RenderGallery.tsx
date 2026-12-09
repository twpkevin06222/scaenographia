/** Concept renders, grouped by variant and room, each with a before/after slider over the plain
 * 3D view. Approving one makes it the room's style lock. Renders never edit the scene. */
import { useCallback, useEffect, useState } from "react";
import { artifactUrl } from "../api";
import { approveRender, listRenders, type RenderEntry, type RenderOutput } from "./api";
import { useDesign } from "./store";

function BeforeAfter({ before, after }: { before: string; after: string }) {
  const [at, setAt] = useState(50);
  return (
    <div className="before-after">
      <img src={before} alt="3D view" />
      <img src={after} alt="Render" style={{ clipPath: `inset(0 0 0 ${at}%)` }} />
      <input
        type="range"
        min={0}
        max={100}
        value={at}
        onChange={(e) => setAt(Number(e.target.value))}
        aria-label="Before and after"
      />
    </div>
  );
}

/** variantId: show only that variant's renders (compare mode). */
export function RenderGallery({ projectId, variantId: only }: { projectId: string; variantId?: string }) {
  const { variants, resolved } = useDesign();
  const [renders, setRenders] = useState<RenderEntry[]>([]);
  const [error, setError] = useState<string | null>(null);
  const load = useCallback(
    () => listRenders(projectId).then(setRenders, (e: unknown) => setError(String(e))),
    [projectId],
  );
  useEffect(() => void load(), [load]);

  const variantName = (id: string) => variants.find((v) => v.id === id)?.name ?? "deleted variant";
  const roomName = (id: string | null) =>
    id === null ? "No room" : (resolved?.rooms.find((r) => r.id === id)?.label ?? id);
  const groups = new Map<string, Map<string, RenderEntry[]>>();
  for (const e of only ? renders.filter((x) => x.variant_id === only) : renders) {
    const rooms = groups.get(e.variant_id) ?? new Map<string, RenderEntry[]>();
    groups.set(e.variant_id, rooms);
    const key = e.room_id ?? "";
    rooms.set(key, [...(rooms.get(key) ?? []), e]);
  }

  async function approve(e: RenderEntry, o: RenderOutput) {
    try {
      await approveRender(projectId, e.id, o.id, !o.approved);
      await load();
    } catch (err) {
      setError(String(err));
    }
  }

  return (
    <div className="render-gallery">
      <div className="toolbar">
        <button onClick={() => void load()}>Refresh</button>
        {error && <span className="error">{error}</span>}
      </div>
      {groups.size === 0 && <p className="empty">No renders yet: use Render… in the 3D view.</p>}
      {[...groups].map(([variantId, rooms]) => (
        <section key={variantId}>
          <h2>{variantName(variantId)}</h2>
          {[...rooms].map(([roomId, entries]) => (
            <div key={roomId} className="render-room">
              <h3>{roomName(roomId || null)}</h3>
              <div className="render-cards">
                {entries.flatMap((e) => {
                  const before = artifactUrl(projectId, `renders/${e.id}/beauty.png`);
                  if (e.outputs.length === 0)
                    return [
                      <figure key={e.id}>
                        <img src={before} alt="3D view" />
                        <figcaption>{e.view ?? "view"}: no image yet</figcaption>
                      </figure>,
                    ];
                  return e.outputs.map((o) => (
                    <figure key={`${e.id}/${o.id}`} className={o.approved ? "approved" : ""}>
                      <BeforeAfter before={before} after={artifactUrl(projectId, o.image)} />
                      <figcaption>
                        <label title="The room's first approved render is its style lock">
                          <input type="checkbox" checked={o.approved} onChange={() => void approve(e, o)} /> Approved
                        </label>
                        <span>
                          {o.backend} · seed {o.seed} · {o.lighting ?? "daylight"}
                          {o.style_lock ? " · style locked" : ""}
                        </span>
                        <details>
                          <summary>Prompt</summary>
                          <p>{o.prompt}</p>
                          <p className="hint">{JSON.stringify(o.strengths)}</p>
                        </details>
                      </figcaption>
                    </figure>
                  ));
                })}
              </div>
            </div>
          ))}
        </section>
      ))}
    </div>
  );
}
