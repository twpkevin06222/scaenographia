import { useEffect, useState } from "react";
import { artifactUrl } from "../api";
import * as api from "./api";
import { ReferenceViewer } from "./ReferenceViewer";
import { proposalOps, useDesign } from "./store";

type Ref = { id: string; path: string };

/** Region prompting: text and reference images about the drawn region (or the selection), the
 * answer as candidates to pick from, previewed as a ghost, then accepted or rejected. */
export function PromptPanel({
  projectId,
  catalog,
  onCatalogChange,
}: {
  projectId: string;
  catalog: Record<string, api.CatalogItem>;
  onCatalogChange: () => void;
}) {
  const { variantId, region, selection, proposal, ghost, resolved, busy, setRegion, propose, apply, setError } =
    useDesign();
  const [text, setText] = useState("");
  const [refs, setRefs] = useState<Ref[]>([]);
  const [attached, setAttached] = useState<string[]>([]);
  const [asking, setAsking] = useState(false);
  const [viewing, setViewing] = useState<Ref | null>(null);

  useEffect(() => {
    api
      .listReferences(projectId)
      .then((rs) => setRefs(rs.flatMap(({ id, path }) => (id && path ? [{ id, path }] : []))))
      .catch(() => setRefs([]));
  }, [projectId]);

  const selected =
    selection && selection.kind !== "issue" && selection.kind !== "dimension"
      ? [selection.surface ?? selection.id]
      : [];
  const canAsk = !!variantId && !!text.trim() && (region !== null || selected.length > 0) && !asking;

  async function ask() {
    if (!variantId) return;
    setAsking(true);
    try {
      const plan = await api.regionPrompt(projectId, variantId, {
        region,
        text: text.trim(),
        reference_image_ids: attached,
        selected_ids: region ? [] : selected,
      });
      propose({ plan, picks: plan.calls.map(() => 0) });
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setAsking(false);
    }
  }

  async function upload(files: FileList | null) {
    for (const file of Array.from(files ?? [])) {
      try {
        const id = await api.uploadReference(projectId, file);
        setRefs((r) => [...r, { id, path: `inputs/references/${id}${file.name.slice(file.name.lastIndexOf("."))}` }]);
        setAttached((a) => [...a, id]);
      } catch (e) {
        setError(`reference not uploaded: ${String(e)}`);
      }
    }
  }

  async function remove(id: string) {
    if (!confirm("Delete this reference image? Objects already made from it are kept.")) return;
    try {
      await api.deleteReference(projectId, id);
      setRefs((rs) => rs.filter((r) => r.id !== id));
      setAttached((a) => a.filter((x) => x !== id));
      if (viewing?.id === id) setViewing(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }

  async function accept() {
    if (!proposal) return;
    const ops = proposalOps(proposal);
    if (ops.length === 0) return;
    if (await apply(ops)) propose(null);
  }

  // Warnings the pending change would add, compared by message.
  const before = new Set(resolved?.warnings.map((w) => w.message));
  const added = proposal && ghost ? ghost.warnings.filter((w) => !before.has(w.message)) : [];

  return (
    <div className="prompt-panel">
      <p className="hint">
        {region
          ? `Region: ${region.kind}.`
          : selected.length
            ? `Region: the selected ${selection?.surface ?? selection?.kind ?? ""}.`
            : "Draw a box, lasso, line (double-click to finish) or point, or select something."}
        {region && (
          <button className="link" onClick={() => setRegion(null)}>
            clear
          </button>
        )}
      </p>
      <textarea
        rows={3}
        placeholder="e.g. a glass partition here with a door in the middle"
        value={text}
        onChange={(e) => setText(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter" && (e.ctrlKey || e.metaKey) && canAsk) void ask();
        }}
      />
      <div className="refs">
        {refs.map((r) => (
          <span key={r.id} className="ref">
            <img
              src={artifactUrl(projectId, r.path)}
              className={attached.includes(r.id) ? "attached" : ""}
              title={`${attached.includes(r.id) ? "Attached (click to detach)" : "Click to attach"}; double-click to cut an object out of it`}
              onClick={() => setAttached((a) => (a.includes(r.id) ? a.filter((x) => x !== r.id) : [...a, r.id]))}
              onDoubleClick={() => setViewing(r)}
            />
            <button className="remove" title="Delete this reference image" onClick={() => void remove(r.id)}>
              ×
            </button>
          </span>
        ))}
        <label className="button" title="Attach a reference image">
          + image
          <input type="file" accept="image/*" multiple hidden onChange={(e) => void upload(e.target.files)} />
        </label>
      </div>
      <button className="primary" disabled={!canAsk} onClick={() => void ask()} title="Ctrl+Enter">
        {asking ? "Asking the local model…" : "Ask"}
      </button>

      {viewing && (
        <ReferenceViewer
          projectId={projectId}
          reference={viewing}
          catalog={catalog}
          onClose={() => setViewing(null)}
          onCatalogChange={onCatalogChange}
        />
      )}
      {proposal && (
        <div className="proposal">
          {proposal.plan.calls.map((call, i) => (
            <div key={i} className="call">
              <strong>{call.tool.replaceAll("_", " ")}</strong>
              {call.error && <p className="error">{call.error}</p>}
              {call.candidates.length > 1 && <p className="hint">More than one fits; pick one:</p>}
              {call.candidates.map((c, j) => (
                <label key={j} className="candidate">
                  <input
                    type="radio"
                    name={`call-${i}`}
                    checked={(proposal.picks[i] ?? 0) === j}
                    onChange={() => propose({ ...proposal, picks: proposal.picks.map((p, k) => (k === i ? j : p)) })}
                  />
                  {c.label}
                  {c.confirm && <span className="error"> ⚠ {c.confirm}</span>}
                </label>
              ))}
            </div>
          ))}
          {added.length > 0 && (
            <ul className="warnings">
              {added.map((w, i) => (
                <li key={i} className={w.severity}>
                  {w.message}
                </li>
              ))}
            </ul>
          )}
          <div className="row">
            <button
              className="primary"
              disabled={busy || proposalOps(proposal).length === 0}
              onClick={() => void accept()}
            >
              Accept
            </button>
            <button onClick={() => propose(null)}>Reject</button>
          </div>
        </div>
      )}
    </div>
  );
}
