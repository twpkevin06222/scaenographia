import { useEffect, useState } from "react";
import { artifactUrl, getFit, getScene, promptScene, putScene, type Fit } from "../api";
import { HistoryPanel } from "../components/HistoryPanel";
import { PlanEditor } from "../components/PlanEditor";
import { Viewer3D } from "../components/Viewer3D";
import { loadMeta, saveMeta, type ProjectMeta } from "../meta";
import { useStore } from "../store";

/** Split view: 2D plan editor left, 3D viewer right, both rendering the zustand store's scene. */
export function EditorPage({ projectId }: { projectId: string }) {
  const { scene, metresPerPx, mirrored, dirty, past, future, load, commit, undo, redo, markSaved } = useStore();
  const [meta, setMeta] = useState<ProjectMeta | null>(null); // settings as loaded; the store owns them after
  const [loaded, setLoaded] = useState(false);
  const [fit, setFit] = useState<Fit | null>(null);
  const [status, setStatus] = useState<string | null>(null);
  const [showHistory, setShowHistory] = useState(false);
  const [saves, setSaves] = useState(0); // bumped after each save, so the history reloads

  useEffect(() => {
    Promise.all([getScene(projectId), loadMeta(projectId)])
      .then(([s, m]) => {
        setMeta(m);
        load(s, m.metresPerPx, m.mirrored ?? false);
        setLoaded(true);
      })
      .catch((e: unknown) => setStatus(String(e)));
  }, [projectId, load]);

  useEffect(() => {
    getFit(projectId)
      .then(setFit)
      .catch(() => setFit(null)); // no fit check is shown; the editor still works
  }, [projectId]);

  // Image scale and mirroring are undoable editor state; persist whatever the store holds now.
  useEffect(() => {
    if (!loaded || !meta || (metresPerPx === meta.metresPerPx && mirrored === (meta.mirrored ?? false))) return;
    saveMeta(projectId, { metresPerPx, mirrored })
      .then(setMeta)
      .catch((e: unknown) => setStatus(`settings not saved: ${String(e)}`));
  }, [loaded, meta, projectId, metresPerPx, mirrored]);

  useEffect(() => {
    const warn = (e: BeforeUnloadEvent) => dirty && e.preventDefault();
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [dirty]);

  const [prompt, setPrompt] = useState("");
  const [thinking, setThinking] = useState(false);

  /** The server applies the prompt to the scene shown here (saved or not) and saves the result. */
  async function runPrompt() {
    setThinking(true);
    setStatus(null);
    try {
      const result = await promptScene(projectId, prompt, scene);
      commit(() => result.scene); // one undo step
      markSaved();
      setSaves((n) => n + 1);
      setStatus(result.applied.join("; "));
      setPrompt("");
    } catch (e) {
      setStatus(String(e));
    } finally {
      setThinking(false);
    }
  }

  async function save() {
    setStatus("saving…");
    try {
      await putScene(projectId, scene);
      markSaved();
      setSaves((n) => n + 1);
      setStatus("saved");
    } catch (e) {
      setStatus(String(e));
    }
  }

  return (
    <div className="editor">
      <header className="toolbar">
        <a className="home-link" href={`#/p/${projectId}`} title="Back to the project">
          <img src="/images/logo.png" alt="" />
          <span>← Project</span>
        </a>
        <button onClick={undo} disabled={past.length === 0} title="Ctrl+Z">
          Undo
        </button>
        <button onClick={redo} disabled={future.length === 0} title="Ctrl+Shift+Z">
          Redo
        </button>
        <button onClick={() => void save()} disabled={!loaded} className={dirty ? "primary" : ""}>
          Save{dirty ? " *" : ""}
        </button>
        <form
          className="row prompt"
          onSubmit={(e) => {
            e.preventDefault();
            void runPrompt();
          }}
        >
          <input
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            placeholder="e.g. put a sofa against the north wall of the living room"
            disabled={!loaded || thinking}
            aria-label="Furnishing prompt"
          />
          <button type="submit" disabled={!loaded || thinking || !prompt.trim()}>
            {thinking ? "Thinking…" : "Apply"}
          </button>
        </form>
        <button className={showHistory ? "active" : ""} onClick={() => setShowHistory((v) => !v)}>
          History
        </button>
        {status && <span className={/^\d{3} |Error|error/.test(status) ? "error" : "hint"}>{status}</span>}
      </header>
      {loaded ? (
        <div className="split">
          {showHistory && (
            <HistoryPanel
              projectId={projectId}
              refresh={saves}
              onRestore={(restored, version) => {
                commit(() => restored); // one undo step: Undo brings back what was on screen
                markSaved();
                setSaves((n) => n + 1);
                setStatus(`restored version ${version}`);
              }}
            />
          )}
          <PlanEditor imageUrl={meta?.floorplan ? artifactUrl(projectId, meta.floorplan) : null} videoFit={fit} />
          {/* remount on calibration: the viewer frames the plan once, and the plan just changed size */}
          <Viewer3D key={metresPerPx} projectId={projectId} />
        </div>
      ) : (
        <p className="page">Loading scene…</p>
      )}
    </div>
  );
}
