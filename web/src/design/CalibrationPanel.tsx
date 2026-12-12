import { useEffect, useState } from "react";
import { API, artifactUrl } from "../api";
import * as api from "./api";
import { useCalibration, type Pair } from "./calibration";
import { useDesign } from "./store";
import { formatLength, useUnits } from "../lib/units";

const KIND_UNITS: Record<api.Measurement["kind"], string> = {
  wall_length: "length",
  ceiling_height: "ceiling",
  opening_offset: "position",
  opening_width: "width",
  sill_height: "sill",
  head_height: "head",
};
const LOW_CONFIDENCE = 0.5;

/** Check the plan against the built house: run calibrate on the video (or a RoomPlan scan),
 * review where they differ and accept chosen differences as a new as-built base. */
export function CalibrationPanel({ projectId }: { projectId: string }) {
  const d = useDesign();
  const c = useCalibration();
  const units = useUnits((s) => s.units);
  const [source, setSource] = useState<"video" | "roomplan">("video");
  const [frontDoor, setFrontDoor] = useState(false);
  const [chosen, setChosen] = useState<Set<string>>(new Set());
  const [status, setStatus] = useState<string | null>(null);
  const [running, setRunning] = useState(false);

  const load = () =>
    api
      .getCalibration(projectId)
      .then((data) => {
        c.set({ data, frame: null, highlight: null });
        setChosen(new Set());
      })
      .catch((e: unknown) => d.setError(String(e)));

  useEffect(() => {
    void load();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [projectId]);

  async function run(extra: object = {}) {
    setRunning(true);
    setStatus("measuring…");
    try {
      await api.runJob(projectId, "calibrate", { source, front_door: frontDoor, ...extra }, (s) =>
        setStatus(s.message ?? "measuring…"),
      );
      c.set({ picking: false, pairs: [] });
      await load();
      setStatus(null);
    } catch (e) {
      setStatus(null);
      d.setError(`calibrate: ${String(e)}`);
    } finally {
      setRunning(false);
    }
  }

  async function accept() {
    try {
      const r = await api.acceptCalibration(projectId, [...chosen]);
      await d.refreshVariants();
      if (d.variantId) await d.selectVariant(d.variantId);
      const kept = r.kept.map((k) => `${k.name} (${k.error})`).join("; ");
      setStatus(
        `Base ${r.version} created with ${r.ops.length} corrections; ${r.rebased.length} variants rebased` +
          (kept ? `; kept on the old base: ${kept}` : "."),
      );
      setChosen(new Set());
    } catch (e) {
      d.setError(`accept: ${String(e)}`);
    }
  }

  const data = c.data;
  const latest = Math.max(0, ...d.bases);
  const stale = data !== null && data.base_version !== latest;
  const diffs = (data?.measurements ?? [])
    .filter((m) => m.differs)
    .sort((a, b) => Math.abs(b.measured - b.plan) - Math.abs(a.measured - a.plan));
  const complete = c.pairs.filter((p) => p.to).length;
  const toggle = (id: string) =>
    setChosen((s) => {
      const n = new Set(s);
      if (!n.delete(id)) n.add(id);
      return n;
    });

  return (
    <div className="calibration-panel">
      <label className="field">
        Survey
        <select value={source} onChange={(e) => setSource(e.target.value as typeof source)}>
          <option value="video">Video walkthrough</option>
          <option value="roomplan">RoomPlan scan (USDZ)</option>
        </select>
      </label>
      {source === "roomplan" && (
        <label className="field">
          Scan
          <input
            type="file"
            accept=".usdz,.usd,.usdc,.usda"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f)
                api
                  .uploadRoomplan(projectId, f)
                  .then(() => setStatus(`${f.name} uploaded`))
                  .catch((err: unknown) => d.setError(String(err)));
            }}
          />
        </label>
      )}
      {source === "video" && (
        <label className="check">
          <input type="checkbox" checked={frontDoor} onChange={(e) => setFrontDoor(e.target.checked)} />
          The video starts at the front door
        </label>
      )}
      <button className="primary" disabled={running || d.bases.length === 0} onClick={() => void run()}>
        Measure
      </button>
      {status && <p className="hint">{status}</p>}
      {data && (
        <>
          <p className={data.fit.reliable ? "hint" : "error"}>
            {data.source === "video" ? "Video" : "RoomPlan"} fit ({data.fit.method}):{" "}
            {(data.fit.inlier_ratio * 100).toFixed(0)}% of walls within 15 cm, median{" "}
            {(data.fit.median_residual_m * 100).toFixed(1)} cm, scale {data.fit.scale.toFixed(3)}.
            {data.fit.reason && ` Unreliable: ${data.fit.reason}.`}
          </p>
          {stale && (
            <p className="error">
              Measured against base {data.base_version}; the latest is {latest}. Measure again before accepting.
            </p>
          )}
          {c.picking ? (
            <div>
              <p className="hint">
                Click a point on the orange survey walls, then where it belongs on the plan. {complete} of 2–3 pairs.
              </p>
              <button disabled={running || complete < 2} onClick={() => void run({ pairs: pairsOf(c.pairs) })}>
                Register with {complete} pairs
              </button>
              <button onClick={() => c.set({ picking: false, pairs: [] })}>Cancel</button>
            </div>
          ) : (
            <button onClick={() => c.set({ picking: true, pairs: [] })}>Pick matching points…</button>
          )}
          <h4>
            Differences ({diffs.length} of {data.measurements.length} measured)
          </h4>
          {data.fit.reliable && diffs.length === 0 && <p className="hint">Everything measured agrees within 3 cm.</p>}
          <ul className="differences">
            {diffs.map((m) => (
              <li
                key={m.id}
                className={`${m.id === c.highlight ? "selected" : ""}${m.confidence < LOW_CONFIDENCE ? " low" : ""}`}
                onClick={() => c.set({ highlight: m.id === c.highlight ? null : m.id })}
              >
                <input
                  type="checkbox"
                  checked={chosen.has(m.id)}
                  onClick={(e) => e.stopPropagation()}
                  onChange={() => toggle(m.id)}
                  title="Accept as an as-built correction"
                />
                {m.label}: plan {formatLength(m.plan, units)}, {data.source === "video" ? "video" : "scan"}{" "}
                {formatLength(m.measured, units)}{" "}
                <span className="hint">
                  ({m.measured > m.plan ? "+" : "−"}
                  {units === "metric"
                    ? `${(Math.abs(m.measured - m.plan) * 100).toFixed(0)} cm`
                    : formatLength(Math.abs(m.measured - m.plan), units)}{" "}
                  {KIND_UNITS[m.kind]}, confidence {(m.confidence * 100).toFixed(0)}%)
                </span>
              </li>
            ))}
          </ul>
          <button className="primary" disabled={chosen.size === 0 || stale} onClick={() => void accept()}>
            Accept {chosen.size} as as-built
          </button>
          {data.cameras.length > 0 && (
            <label className="check">
              <input
                type="checkbox"
                checked={c.showPath}
                onChange={(e) => c.set({ showPath: e.target.checked, frame: null })}
              />
              Camera path (click it for the video frame)
            </label>
          )}
          {c.showPath && c.frame && (
            <figure className="video-frame">
              <img src={artifactUrl(projectId, `frames/${c.frame.file}`)} alt={`Video frame at ${c.frame.t}s`} />
              <figcaption>
                {c.frame.file} at {c.frame.t.toFixed(1)} s
              </figcaption>
            </figure>
          )}
          {data.cloud && d.variantId && (
            <a
              className="button"
              href={`${API}/projects/${projectId}/variants/${d.variantId}/export.glb?reference_cloud=true`}
              download
            >
              Export glTF with point cloud
            </a>
          )}
        </>
      )}
    </div>
  );
}

const pairsOf = (pairs: Pair[]) => pairs.flatMap((p) => (p.to ? [[p.from, p.to]] : []));
