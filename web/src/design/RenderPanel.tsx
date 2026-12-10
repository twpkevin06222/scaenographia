/** "Render this view": capture the 3D view's control passes, store them, and queue a concept
 * render (the render_concept worker stage). Results land in the Renders gallery. */
import { useEffect, useState } from "react";
import type { Passes } from "./capture";
import { LONG_SIDES, type LongSide } from "./renderSize";
import { renderBackends, runJob, uploadRender, type RenderBackend } from "./api";
import type { SavedView } from "../types/scene";

type Camera = Omit<SavedView, "name">;

export function RenderPanel(props: {
  projectId: string;
  variantId: string;
  view: string | null;
  lighting: string | null;
  capture: (long: LongSide) => Promise<{ camera: Camera; passes: Passes }>;
}) {
  const { projectId, variantId, view, lighting, capture } = props;
  const [open, setOpen] = useState(false);
  const [backends, setBackends] = useState<RenderBackend[]>([]);
  const [backend, setBackend] = useState("qwen_edit");
  const [long, setLong] = useState<LongSide>(1024);
  const [extra, setExtra] = useState("");
  const [lock, setLock] = useState(true);
  const [status, setStatus] = useState<string | null>(null);
  const chosen = backends.find((b) => b.name === backend);
  const missing = chosen && !chosen.available;
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (open && backends.length === 0)
      renderBackends().then(
        (bs) => {
          setBackends(bs);
          // Start on one that can run: the default may not be downloaded.
          setBackend((cur) =>
            bs.find((b) => b.name === cur)?.available ? cur : (bs.find((b) => b.available)?.name ?? cur),
          );
        },
        (e: unknown) => setStatus(String(e)),
      );
  }, [open, backends.length]);

  async function go() {
    setBusy(true);
    try {
      setStatus("capturing…");
      const { camera, passes } = await capture(long);
      setStatus("uploading…");
      const renderId = await uploadRender(
        projectId,
        {
          variant_id: variantId,
          view,
          camera: { ...camera, width: passes.width, height: passes.height },
          legend: passes.legend,
        },
        passes,
      );
      setStatus("queued");
      await runJob(
        projectId,
        "render_concept",
        { render_id: renderId, backend, lighting, extra_text: extra, style_lock: lock },
        (s) => setStatus(s.status === "queued" ? "queued" : `${s.message ?? "rendering"}…`),
      );
      setStatus("done: see Renders");
    } catch (e) {
      setStatus(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <span className="render-panel">
      <button className={open ? "active" : ""} onClick={() => setOpen(!open)} title="Concept render of this view">
        Render…
      </button>
      {open && (
        <div className="render-popover">
          <label>
            Backend
            <select value={backend} onChange={(e) => setBackend(e.target.value)}>
              {backends.map((b) => (
                <option key={b.name} value={b.name} title={`${b.models.join(" + ")} (${b.licence})`}>
                  {b.name}
                  {b.available ? "" : " (not available)"}
                </option>
              ))}
            </select>
          </label>
          <label>
            Size
            <select value={long} onChange={(e) => setLong(Number(e.target.value) as LongSide)}>
              {LONG_SIDES.map((n) => (
                <option key={n} value={n}>
                  {n} px long side
                </option>
              ))}
            </select>
          </label>
          <label>
            Extra
            <input value={extra} onChange={(e) => setExtra(e.target.value)} placeholder="e.g. linen curtains" />
          </label>
          <label title="Reuse this room's first approved render as a style reference">
            <input type="checkbox" checked={lock} onChange={(e) => setLock(e.target.checked)} /> Style lock
          </label>
          <span className="hint">Lighting: {lighting ?? "daylight"}</span>
          {missing && (
            <span className="error" role="alert">
              Model not available: {chosen.name} is not downloaded ({chosen.models.join(", ")}).
            </span>
          )}
          <button className="primary" disabled={busy || missing} onClick={() => void go()}>
            Render this view
          </button>
          {status && <span className="hint">{status}</span>}
        </div>
      )}
    </span>
  );
}
