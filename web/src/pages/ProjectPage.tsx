import { useEffect, useState } from "react";
import {
  artifactUrl,
  createProject,
  listProjects,
  renameProject,
  getJob,
  startJob,
  STAGES,
  uploadFloorplan,
  uploadVideo,
  VIDEO_PIPELINE,
  type JobStatus,
  type ProjectInfo,
} from "../api";
import {
  isCalibrated,
  loadMeta,
  recentProjects,
  rememberProject,
  saveMeta,
  type MetaPatch,
  type ProjectMeta,
} from "../meta";

const DONE = new Set(["finished", "failed", "stopped", "canceled", "blocked"]);

export function HomePage() {
  const [name, setName] = useState("");
  const [error, setError] = useState<string | null>(null);
  async function create() {
    try {
      const p = await createProject(name.trim() || "untitled");
      rememberProject(p.id, p.name);
      location.hash = `#/p/${p.id}`;
    } catch (e) {
      setError(String(e));
    }
  }
  const recent = recentProjects();
  const [info, setInfo] = useState<Record<string, ProjectInfo>>({});
  useEffect(() => {
    listProjects()
      .then((ps) => setInfo(Object.fromEntries(ps.map((p) => [p.id, p]))))
      .catch(() => undefined); // the list still works without thumbnails and dates
  }, []);
  return (
    <main className="page home">
      <header className="hero">
        <img className="hero-logo" src="/images/logo.png" alt="" />
        <h1>scaenographia</h1>
        <p className="tagline">From floor plan to furnished concept: design in 2D, see it in 3D, render it locally.</p>
        <p className="stages">ichnographia · orthographia · scaenographia</p>
      </header>
      <div className="glass">
        <video
          className="teaser"
          src="/videos/scaenographia.mp4"
          poster="/videos/scaenographia.jpg"
          autoPlay
          muted
          loop
          playsInline
          aria-label="Animation: a floor plan becoming a furnished room"
        />
      </div>
      <section className="home-card">
        <h2>New project</h2>
        <form
          onSubmit={(e) => {
            e.preventDefault();
            void create();
          }}
          className="row"
        >
          <input placeholder="Project name" value={name} onChange={(e) => setName(e.target.value)} />
          <button type="submit">Create project</button>
        </form>
        {error && <p className="error">{error}</p>}
      </section>
      {recent.length > 0 && (
        <section className="home-card">
          <h2>Recent</h2>
          <ul className="recent">
            {recent.map(({ id, name }) => {
              const p = info[id];
              return (
                <li key={id}>
                  <a href={`#/p/${id}`}>
                    {p?.floorplan ? (
                      <img className="thumb" src={artifactUrl(id, p.floorplan)} alt="" loading="lazy" />
                    ) : (
                      <span className="thumb" />
                    )}
                    <span className="recent-text">
                      <span className="recent-name">{p?.name ?? name}</span>
                      {p?.created && <time dateTime={p.created}>Created {new Date(p.created).toLocaleString()}</time>}
                    </span>
                  </a>
                </li>
              );
            })}
          </ul>
        </section>
      )}
    </main>
  );
}

export function ProjectPage({ projectId }: { projectId: string }) {
  const [meta, setMeta] = useState<ProjectMeta | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    loadMeta(projectId)
      .then(setMeta)
      .catch((e: unknown) => setError(String(e)));
  }, [projectId]);
  if (!meta) return <ProjectLoading error={error} />;
  return <ProjectView projectId={projectId} meta={meta} setMeta={setMeta} />;
}

function ProjectLoading({ error }: { error: string | null }) {
  return <main className="page">{error ? <pre className="error">{error}</pre> : <p>Loading project…</p>}</main>;
}

type ViewProps = { projectId: string; meta: ProjectMeta; setMeta: (m: ProjectMeta) => void };

function ProjectView({ projectId, meta, setMeta }: ViewProps) {
  const [jobs, setJobs] = useState<Record<string, JobStatus>>({});
  const [videoProgress, setVideoProgress] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  /** Shown at once, then replaced by what the server stored. */
  const update = async (patch: MetaPatch) => {
    setMeta({ ...meta, ...patch });
    setMeta(await saveMeta(projectId, patch));
  };

  // Poll every job that is not finished yet; stop when all are done.
  const active = meta.jobs.filter((id) => !DONE.has(jobs[id]?.status ?? ""));
  const activeKey = active.join(",");
  useEffect(() => {
    if (!activeKey) return;
    let stop = false;
    const poll = async () => {
      const results = await Promise.allSettled(activeKey.split(",").map(getJob));
      if (stop) return;
      setJobs((prev) => {
        const next = { ...prev };
        for (const r of results) if (r.status === "fulfilled") next[r.value.id] = r.value;
        return next;
      });
    };
    void poll();
    const timer = setInterval(poll, 1000);
    return () => {
      stop = true;
      clearInterval(timer);
    };
  }, [activeKey]);

  const calibrated = isCalibrated(meta);
  // The plan's own scale, so re-vectorizing a calibrated plan keeps its metres.
  const paramsFor = (stage: string) => (stage === "vectorize_floorplan" ? { metres_per_px: meta.metresPerPx } : {});

  /** Queue `stages` as a chain: each waits for the one before and is blocked if it fails. */
  async function queue(stages: readonly string[]) {
    const ids: string[] = [];
    for (const stage of stages) ids.push((await startJob(projectId, stage, paramsFor(stage), ids.at(-1))).job_id);
    await update({ jobs: [...ids.reverse(), ...meta.jobs] });
  }

  async function run<T>(action: () => Promise<T>) {
    setError(null);
    try {
      return await action();
    } catch (e) {
      setError(String(e));
    }
  }

  async function rename() {
    const name = prompt("Project name", meta.name ?? "")?.trim();
    if (!name || name === meta.name) return;
    await run(async () => {
      const p = await renameProject(projectId, name);
      rememberProject(projectId, p.name);
      setMeta({ ...meta, name: p.name });
    });
  }

  return (
    <main className="page">
      <p>
        <a className="home-link" href="#/" title="Back to all projects">
          <img src="/images/logo.png" alt="" />
          <span>← Projects</span>
        </a>
      </p>
      <h1>
        {meta.name ?? "Project"}{" "}
        <button
          className="icon-button"
          onClick={() => void rename()}
          title="Rename this project"
          aria-label="Rename this project"
        >
          <svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true">
            <path
              d="M4 20h4L19 9l-4-4L4 16v4zM14 6l4 4"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
              strokeLinejoin="round"
            />
          </svg>
        </button>
      </h1>
      <p>
        <a className="button" href={`#/p/${projectId}/edit`}>
          Open plan editor + 3D view →
        </a>{" "}
        <a className="button" href={`#/p/${projectId}/design`}>
          Open design editor (variants) →
        </a>
      </p>
      {error && <pre className="error">{error}</pre>}

      <section>
        <h2>Inputs</h2>
        <label className="row">
          Floor plan image
          <input
            type="file"
            accept="image/*"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) void run(async () => update({ floorplan: (await uploadFloorplan(projectId, f)).path }));
            }}
          />
          {meta.floorplan && <code>{meta.floorplan}</code>}
        </label>
        <label className="row">
          Walkthrough video
          <input
            type="file"
            accept="video/*"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (!f) return;
              void run(async () => {
                setVideoProgress(0);
                await update({ video: (await uploadVideo(projectId, f, setVideoProgress)).path });
              }).finally(() => setVideoProgress(null));
            }}
          />
          {videoProgress !== null && <progress value={videoProgress} />}
          {meta.video && videoProgress === null && <code>{meta.video}</code>}
        </label>
      </section>

      <section>
        <h2>Stages</h2>
        <div className="row">
          <button
            className="primary"
            disabled={!meta.video}
            onClick={() => void run(() => queue(calibrated ? VIDEO_PIPELINE : VIDEO_PIPELINE.slice(0, -1)))}
          >
            Run video pipeline ({(calibrated ? VIDEO_PIPELINE : VIDEO_PIPELINE.slice(0, -1)).join(" → ")})
          </button>
        </div>
        {!calibrated && (
          <p className="hint">
            Register is off until the plan is calibrated: in the plan editor, draw the reference line over a known
            length, then save. Registering an uncalibrated plan gives a wrong scale.
          </p>
        )}
        <div className="row">
          {STAGES.map((stage) => (
            <button
              key={stage}
              disabled={stage === "register" && !calibrated}
              onClick={() => void run(() => queue([stage]))}
            >
              Run {stage}
            </button>
          ))}
        </div>
        <table className="jobs">
          <thead>
            <tr>
              <th>Stage</th>
              <th>Status</th>
              <th>Progress</th>
              <th>Peak VRAM</th>
              <th>Result / error</th>
            </tr>
          </thead>
          <tbody>
            {meta.jobs.map((id) => {
              const j = jobs[id];
              return (
                <tr key={id} className={j?.status ?? ""}>
                  <td title={id}>{j?.stage ?? "…"}</td>
                  <td>{j?.status ?? "…"}</td>
                  <td>
                    <progress value={j?.progress ?? 0} /> {j?.message}
                  </td>
                  <td>{j?.peak_vram_mb != null ? `${j.peak_vram_mb} MB` : ""}</td>
                  <td>
                    <pre>
                      {j?.error ? j.error.trim().split("\n").at(-1) : j?.result ? JSON.stringify(j.result) : ""}
                    </pre>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </section>
    </main>
  );
}
