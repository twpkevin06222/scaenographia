import { useSyncExternalStore } from "react";
import { DesignPage } from "./design/DesignPage";
import { EditorPage } from "./pages/EditorPage";
import { HomePage, ProjectPage } from "./pages/ProjectPage";

const subscribe = (cb: () => void) => {
  window.addEventListener("hashchange", cb);
  return () => window.removeEventListener("hashchange", cb);
};

/** Hash routes: #/ projects, #/p/<id> project, #/p/<id>/edit legacy split editor,
 * #/p/<id>/design 2D design editor (variants and ops). */
export default function App() {
  const hash = useSyncExternalStore(subscribe, () => location.hash);
  const m = /^#\/p\/([0-9a-f]{32})(\/edit|\/design)?$/.exec(hash);
  const id = m?.[1];
  if (!id) return <HomePage />;
  if (m[2] === "/design") return <DesignPage key={id} projectId={id} />;
  return m[2] ? <EditorPage key={id} projectId={id} /> : <ProjectPage key={id} projectId={id} />;
}
