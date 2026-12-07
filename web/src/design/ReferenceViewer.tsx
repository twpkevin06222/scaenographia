import { useRef, useState, type PointerEvent } from "react";
import { API, artifactUrl, type JobStatus } from "../api";
import * as api from "./api";

type Ref = { id: string; path: string };
type Cut = { draft_id: string; cutout: string; score: number };
type Reading = {
  category: string;
  style_tags: string[];
  materials: string[];
  colours: string[];
  dimensions: { width_cm: number | null; depth_cm: number | null; height_cm: number | null } | null;
  confidence: number;
};
type Made = { asset_id: string; source: string; score?: number; match?: string; dims_from: string };
type Dims = { w: string; d: string; h: string };

const num = (v: number | null | undefined) => (v == null ? "" : String(Math.round(v)));

/** "Make this table here" from a photo: click or box the object, SAM cuts it out, the local
 * VLM reads it, then the catalogue is searched (SigLIP 2) or a model generated (TRELLIS.2). The
 * result joins the catalogue, ready for region prompting (it is offered as a reference object). */
export function ReferenceViewer({
  projectId,
  reference,
  catalog,
  onClose,
  onCatalogChange,
}: {
  projectId: string;
  reference: Ref;
  catalog: Record<string, api.CatalogItem>;
  onClose: () => void;
  onCatalogChange: () => void;
}) {
  const img = useRef<HTMLImageElement>(null);
  const [drag, setDrag] = useState<{ x0: number; y0: number; x1: number; y1: number } | null>(null);
  const [cut, setCut] = useState<Cut | null>(null);
  const [reading, setReading] = useState<Reading | null>(null);
  const [category, setCategory] = useState("");
  const [dims, setDims] = useState<Dims>({ w: "", d: "", h: "" });
  const [made, setMade] = useState<Made | null>(null);
  const [status, setStatus] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [natural, setNatural] = useState({ w: 1, h: 1 }); // the image's own pixel size
  const [rev, setRev] = useState(0); // a turned model keeps its file names: refetch its pictures

  const busy = status !== null;
  const progress = (s: JobStatus) => setStatus(s.message ?? s.status ?? "working");

  async function step<T>(label: string, stage: string, params: object): Promise<T | null> {
    setStatus(label);
    setError(null);
    try {
      return (await api.runJob(projectId, stage, params, progress)) as T;
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      return null;
    } finally {
      setStatus(null);
    }
  }

  /** Image pixels for a pointer position (the image is shown scaled). */
  const toImage = (e: PointerEvent) => {
    const el = img.current;
    if (!el) return { x: 0, y: 0 };
    const r = el.getBoundingClientRect();
    return {
      x: ((e.clientX - r.left) / r.width) * el.naturalWidth,
      y: ((e.clientY - r.top) / r.height) * el.naturalHeight,
    };
  };

  async function segment(params: { point?: number[]; box?: number[] }) {
    setCut(null);
    setReading(null);
    setMade(null);
    const c = await step<Cut>("Cutting it out (SAM 2.1)…", "segment_reference", {
      reference_id: reference.id,
      ...params,
    });
    if (!c) return;
    setCut(c);
    const r = await step<Reading>("Reading it (local VLM)…", "read_reference", { draft_id: c.draft_id });
    if (!r) return;
    setReading(r);
    setCategory(r.category);
    setDims({ w: num(r.dimensions?.width_cm), d: num(r.dimensions?.depth_cm), h: num(r.dimensions?.height_cm) });
  }

  function release(e: PointerEvent) {
    if (!drag || busy) return;
    const { x, y } = toImage(e);
    setDrag(null);
    const [x0, y0, x1, y1] = [Math.min(drag.x0, x), Math.min(drag.y0, y), Math.max(drag.x0, x), Math.max(drag.y0, y)];
    const small = (x1 - x0) * (y1 - y0) < 100; // a click, not a box
    void segment(small ? { point: [x, y] } : { box: [x0, y0, x1, y1] });
  }

  const typed = dims.w && dims.d && dims.h ? { w: Number(dims.w), d: Number(dims.d), h: Number(dims.h) } : null;

  async function make(mode: "auto" | "generate") {
    if (!cut) return;
    const m = await step<Made>(
      mode === "generate" ? "Generating a 3D model (TRELLIS.2, a few minutes)…" : "Searching the catalogue…",
      "make_object",
      { draft_id: cut.draft_id, mode, category: category || undefined, dims_cm: typed ?? undefined },
    );
    if (m) {
      setMade(m);
      onCatalogChange();
    }
  }

  async function turn(quarter: number) {
    if (!made) return;
    if (await step("Turning…", "reorient_object", { asset_id: made.asset_id, turn: quarter })) {
      setRev((r) => r + 1);
      onCatalogChange();
    }
  }

  async function importModel(file: File | undefined) {
    if (!file || !category) return;
    try {
      const name = await api.uploadModel(projectId, file);
      const m = await step<Made>("Normalizing the model…", "import_object", {
        file: name,
        category,
        dims_cm: typed ?? undefined,
      });
      if (m) {
        setMade({ ...m, source: "imported" });
        onCatalogChange();
      }
    } catch (e) {
      setError(String(e));
    }
  }

  const item = made ? catalog[made.asset_id] : undefined;
  const box = drag && {
    x: Math.min(drag.x0, drag.x1),
    y: Math.min(drag.y0, drag.y1),
    w: Math.abs(drag.x1 - drag.x0),
    h: Math.abs(drag.y1 - drag.y0),
  };

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="reference-viewer" onClick={(e) => e.stopPropagation()}>
        <header>
          <strong>Reference object</strong>
          <span className="hint">Drag a box around the object (a click picks only the part under it).</span>
          <button className="link" onClick={onClose}>
            close
          </button>
        </header>
        <div className="panes">
          <div className="source">
            <img
              ref={img}
              src={artifactUrl(projectId, reference.path)}
              draggable={false}
              alt="reference"
              onLoad={(e) => setNatural({ w: e.currentTarget.naturalWidth, h: e.currentTarget.naturalHeight })}
              onPointerDown={(e) => {
                if (busy) return;
                const { x, y } = toImage(e);
                e.currentTarget.setPointerCapture(e.pointerId);
                setDrag({ x0: x, y0: y, x1: x, y1: y });
              }}
              onPointerMove={(e) => drag && setDrag({ ...drag, ...((p) => ({ x1: p.x, y1: p.y }))(toImage(e)) })}
              onPointerUp={release}
            />
            {box && (
              <svg className="overlay" viewBox={`0 0 ${natural.w} ${natural.h}`} preserveAspectRatio="none">
                <rect {...{ x: box.x, y: box.y, width: box.w, height: box.h }} />
              </svg>
            )}
          </div>
          <div className="result">
            {cut && <img className="cutout" src={artifactUrl(projectId, cut.cutout)} alt="cutout" />}
            {reading && (
              <dl>
                <dt>Looks like</dt>
                <dd>
                  <input value={category} onChange={(e) => setCategory(e.target.value)} />
                  <span className="hint"> ({Math.round(reading.confidence * 100)}% sure)</span>
                </dd>
                <dt>Style</dt>
                <dd>{reading.style_tags.join(", ")}</dd>
                <dt>Materials</dt>
                <dd>{[...reading.materials, ...reading.colours].join(", ")}</dd>
                <dt>Size (cm)</dt>
                <dd className="dims">
                  {(["w", "d", "h"] as const).map((k) => (
                    <input
                      key={k}
                      type="number"
                      min={1}
                      placeholder={k.toUpperCase()}
                      title={{ w: "width", d: "depth", h: "height" }[k]}
                      value={dims[k]}
                      onChange={(e) => setDims({ ...dims, [k]: e.target.value })}
                    />
                  ))}
                </dd>
              </dl>
            )}
            {reading && (
              <p className="hint">
                {typed
                  ? "Your sizes win."
                  : "No full size given: the region box or a typical size for the category is used."}
              </p>
            )}
            <div className="row">
              <button className="primary" disabled={!cut || busy} onClick={() => void make("auto")}>
                Find or generate
              </button>
              <button disabled={!cut || busy} onClick={() => void make("generate")}>
                Generate
              </button>
              <label
                className={`button${!category || busy ? " disabled" : ""}`}
                title="Use your own GLB, glTF, OBJ or FBX"
              >
                Import model…
                <input
                  type="file"
                  accept=".glb,.gltf,.obj,.fbx"
                  hidden
                  disabled={!category || busy}
                  onChange={(e) => void importModel(e.target.files?.[0])}
                />
              </label>
            </div>
            {status && <p className="hint">{status}</p>}
            {error && <p className="error">{error}</p>}
            {made && (
              <div className="made">
                <p>
                  {made.source === "retrieved"
                    ? `Found in the catalogue: ${made.match ?? ""} (match ${(made.score ?? 0).toFixed(2)})`
                    : made.source === "generated"
                      ? "Generated from your image."
                      : "Imported."}{" "}
                  Size from: {made.dims_from}.
                </p>
                {item?.thumbnail && <img src={`${API}/${item.thumbnail}?v=${rev}`} alt="3/4 view" />}
                {item?.symbol && <img className="symbol" src={`${API}/${item.symbol}?v=${rev}`} alt="plan symbol" />}
                {made.source !== "retrieved" && (
                  <div className="row">
                    <span className="hint">Front wrong?</span>
                    <button disabled={busy} onClick={() => void turn(2)}>
                      Flip
                    </button>
                    <button disabled={busy} onClick={() => void turn(1)}>
                      Turn 90°
                    </button>
                  </div>
                )}
                <p className="hint">Attach this image to a prompt to place it: “this table here”.</p>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
