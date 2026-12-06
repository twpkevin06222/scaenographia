import { useEffect, useState } from "react";
import { getHistory, restoreVersion, type SceneVersion } from "../api";
import type { Scene } from "../types/legacy_scene";

const SOURCES: Record<string, string> = {
  editor: "saved in editor",
  prompt: "prompt",
  restore: "restored",
  import: "imported",
  vectorize_floorplan: "floor plan read",
  register: "video registered",
};

type Props = {
  projectId: string;
  /** Bumped by the page after every save or prompt, so the list reloads. */
  refresh: number;
  onRestore: (scene: Scene, version: number) => void;
};

/** The scene's saved versions, newest first; restoring one saves it again as the newest. */
export function HistoryPanel({ projectId, refresh, onRestore }: Props) {
  const [versions, setVersions] = useState<SceneVersion[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    getHistory(projectId)
      .then((v) => {
        setVersions(v);
        setError(null);
      })
      .catch((e: unknown) => setError(String(e)));
  }, [projectId, refresh]);

  async function restore(version: number) {
    setBusy(true);
    try {
      onRestore(await restoreVersion(projectId, version), version);
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  }

  const newest = versions?.at(-1)?.version;
  return (
    <aside className="history" aria-label="Scene history">
      <strong>History</strong>
      {error && <div className="error">{error}</div>}
      {versions?.length === 0 && <div className="hint">Nothing saved yet.</div>}
      <ol>
        {versions
          ?.slice()
          .reverse()
          .map((v) => (
            <li key={v.version} className={v.version === newest ? "current" : ""}>
              <span>v{v.version}</span>
              <span className="what" title={v.note ?? undefined}>
                {SOURCES[v.source] ?? v.source}
                {v.note ? `: ${v.note}` : ""}
              </span>
              <time dateTime={v.created_at} title={new Date(v.created_at).toLocaleString()}>
                {new Date(v.created_at).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}
              </time>
              {v.version !== newest && (
                <button disabled={busy} onClick={() => void restore(v.version)}>
                  Restore
                </button>
              )}
            </li>
          ))}
      </ol>
    </aside>
  );
}
