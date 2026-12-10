/** Concept renders, grouped by variant and room, each with a before/after slider over the plain
 * 3D view. Approving one makes it the room's style lock. Renders never edit the scene; baking the
 * approved ones into textures does, through set_material ops (undo takes them back). */
import { useCallback, useEffect, useRef, useState } from "react";
import { artifactUrl } from "../api";
import {
  approveRender,
  deleteRender,
  listRenderJobs,
  listRenders,
  runJob,
  type RenderEntry,
  type RenderJob,
  type RenderOutput,
} from "./api";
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
  const d = useDesign();
  const { variants, resolved } = d;
  const [renders, setRenders] = useState<RenderEntry[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [baking, setBaking] = useState<string | null>(null); // variant id
  const [baked, setBaked] = useState<string | null>(null);
  const load = useCallback(
    () => listRenders(projectId).then(setRenders, (e: unknown) => setError(String(e))),
    [projectId],
  );
  useEffect(() => void load(), [load]);

  // Renders in the queue or running, polled; when one leaves the queue its image is listed.
  const [jobs, setJobs] = useState<RenderJob[]>([]);
  const running = useRef<string[]>([]);
  const known = useRef<string[]>([]);
  useEffect(() => {
    known.current = renders.map((r) => r.id);
  }, [renders]);
  useEffect(() => {
    const poll = () =>
      listRenderJobs(projectId).then(
        (js) => {
          const ids = js.map((j) => j.id);
          // A job finished (its image is new), or one started for a view this list has not seen.
          const unseen = js.some((j) => !known.current.includes(j.render_id));
          if (unseen || running.current.some((id) => !ids.includes(id))) void load();
          running.current = ids;
          setJobs(js);
        },
        () => undefined,
      ); // the worker or Redis may be down; the gallery still shows what exists
    void poll();
    const t = setInterval(() => void poll(), 1500);
    return () => clearInterval(t);
  }, [projectId, load]);

  async function remove(e: RenderEntry, o?: RenderOutput) {
    const what = o ? "this image" : "this view";
    if (!window.confirm(`Delete ${what}? This cannot be undone.`)) return;
    try {
      await deleteRender(projectId, e.id, o?.id);
      await load();
    } catch (err) {
      setError(String(err));
    }
  }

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

  async function bake(variantId: string) {
    setBaking(variantId);
    setBaked(null);
    setError(null);
    try {
      const r = (await runJob(projectId, "bake_textures", { variant_id: variantId })) as {
        baked: string[];
        skipped: Record<string, string>;
      };
      const skipped = Object.keys(r.skipped).length;
      setBaked(
        `Baked ${r.baked.length} surfaces` +
          (skipped ? `; ${skipped} barely seen, left as they were.` : ".") +
          " Undo takes them back one at a time.",
      );
      if (d.variantId === variantId) await d.selectVariant(variantId);
    } catch (err) {
      setError(String(err));
    } finally {
      setBaking(null);
    }
  }

  return (
    <div className="render-gallery">
      <div className="toolbar">
        <button onClick={() => void load()}>Refresh</button>
        {error && <span className="error">{error}</span>}
        {baked && <span className="hint">{baked}</span>}
      </div>
      {groups.size === 0 && <p className="empty">No renders yet: use Render… in the 3D view.</p>}
      {[...groups].map(([variantId, rooms]) => (
        <section key={variantId}>
          <h2>
            {variantName(variantId)}{" "}
            <button
              disabled={baking !== null || ![...rooms.values()].flat().some((e) => e.outputs.some((o) => o.approved))}
              title="Project the approved renders onto the walls, floors and built-in fronts they see"
              onClick={() => void bake(variantId)}
            >
              {baking === variantId ? "Baking…" : "Bake approved into textures"}
            </button>
          </h2>
          {[...rooms].map(([roomId, entries]) => (
            <div key={roomId} className="render-room">
              <h3>{roomName(roomId || null)}</h3>
              <div className="render-cards">
                {entries.flatMap((e) => {
                  const before = artifactUrl(projectId, `renders/${e.id}/beauty.png`);
                  const pending = jobs
                    .filter((j) => j.render_id === e.id)
                    .map((j) => (
                      <figure key={j.id} className="rendering">
                        <img src={before} alt="3D view" />
                        <figcaption>
                          <progress value={j.progress ?? 0} max={1} />
                          <span>
                            {j.status === "started"
                              ? `${j.message ?? "rendering"} · ${Math.round((j.progress ?? 0) * 100)}%`
                              : "waiting in the queue"}
                          </span>
                        </figcaption>
                      </figure>
                    ));
                  if (e.outputs.length === 0 && pending.length === 0)
                    return [
                      <figure key={e.id}>
                        <img src={before} alt="3D view" />
                        <figcaption>
                          <span>{e.view ?? "view"}: no image yet</span>
                          <button className="danger" onClick={() => void remove(e)}>
                            Delete
                          </button>
                        </figcaption>
                      </figure>,
                    ];
                  const done = e.outputs.map((o) => (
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
                        <button className="danger" onClick={() => void remove(e, o)} title="Delete this image">
                          Delete
                        </button>
                      </figcaption>
                    </figure>
                  ));
                  return [...done, ...pending];
                })}
              </div>
            </div>
          ))}
        </section>
      ))}
    </div>
  );
}
