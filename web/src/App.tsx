import { useSyncExternalStore } from "react";
import { EditorPage } from "./pages/EditorPage";
import { HomePage, ProjectPage } from "./pages/ProjectPage";

const subscribe = (cb: () => void) => {
  window.addEventListener("hashchange", cb);
  return () => window.removeEventListener("hashchange", cb);
};

/** Hash routes: #/ projects, #/p/<id> project, #/p/<id>/edit split editor. */
export default function App() {
  const hash = useSyncExternalStore(subscribe, () => location.hash);
  const m = hash.match(/^#\/p\/([0-9a-f]{32})(\/edit)?$/);
  if (!m) return <HomePage />;
  return m[2] ? <EditorPage key={m[1]} projectId={m[1]} /> : <ProjectPage key={m[1]} projectId={m[1]} />;
}
