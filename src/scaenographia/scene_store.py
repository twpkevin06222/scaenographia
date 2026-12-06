"""Scene store: every save of a project's scene is a new version, so edits keep their history.
It also holds each project's editor settings (plan image scale, mirroring, uploads, job ids).

The backend comes from SCAENOGRAPHIA_DB:
- unset, or a file path: DuckDB, by default data/scaenographia.duckdb (local, no server);
- postgresql://user:password@host/db: PostgreSQL (see infra/docker-compose.yml).
Both hold the same table. The database is the source of truth; scene/scene.json is rewritten after
each save as an export for file-based tools. It is read back only once, to import a project saved
before the store existed.

DuckDB lets one process at a time open the file, and the API and the worker both save scenes, so
each call opens its own short connection and retries while the other process holds the file.
"""

import json
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from scaenographia.scene.legacy import Scene
from scaenographia.storage import data_root, project_dir

SCHEMA = """CREATE TABLE IF NOT EXISTS scene_versions (
    project_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    source TEXT NOT NULL,
    note TEXT,
    scene {json} NOT NULL,
    PRIMARY KEY (project_id, version)
)"""
META_SCHEMA = """CREATE TABLE IF NOT EXISTS project_meta (
    project_id TEXT PRIMARY KEY,
    meta {json} NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
)"""
RETRIES, RETRY_WAIT = (
    100,
    0.05,
)  # up to ~5 s while another process holds the DuckDB file
_ready: set[str] = set()  # databases whose table exists, per process


def _url() -> str:
    return os.environ.get("SCAENOGRAPHIA_DB") or str(
        data_root() / "scaenographia.duckdb"
    )


def _is_postgres(url: str) -> bool:
    return url.startswith(("postgresql://", "postgres://"))


@contextmanager
def _connect() -> Iterator[tuple[Any, str]]:
    """(connection, JSON column type); commits on success, rolls back on error."""
    url = _url()
    if _is_postgres(url):
        import psycopg

        with psycopg.connect(url) as conn:
            yield conn, "JSONB"
        return
    import duckdb

    Path(url).parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(RETRIES):
        try:
            conn = duckdb.connect(url)
            break
        except duckdb.IOException as e:  # the other process has the file open
            if "lock" not in str(e).lower() or attempt == RETRIES - 1:
                raise
            time.sleep(RETRY_WAIT)
    try:
        conn.begin()
        yield conn, "JSON"
        conn.commit()
    except BaseException:
        conn.rollback()
        raise
    finally:
        conn.close()


@contextmanager
def _session() -> Iterator[Any]:
    """A query function for statements written with %s placeholders, all in one transaction."""
    with _connect() as (conn, json_type):
        url = _url()
        if url not in _ready:
            conn.execute(SCHEMA.format(json=json_type))
            conn.execute(META_SCHEMA.format(json=json_type))
            _ready.add(url)

        def query(sql: str, params: tuple = ()) -> list[tuple]:
            if json_type == "JSON":  # DuckDB's placeholder
                sql = sql.replace("%s", "?")
            cur = conn.execute(sql.replace("{json}", json_type), params)
            return cur.fetchall() if cur.description else []

        yield query


def _query(sql: str, params: tuple = ()) -> list[tuple]:
    with _session() as query:
        return query(sql, params)


def _json(value: Any) -> Any:
    # DuckDB returns JSON as text, psycopg parses JSONB.
    return json.loads(value) if isinstance(value, str) else value


def _scene(value: Any) -> Scene:
    # DuckDB returns JSON as text, psycopg parses JSONB into dicts.
    return (
        Scene.model_validate_json(value)
        if isinstance(value, str)
        else Scene.model_validate(value)
    )


def _export(project_id: str, scene: Scene) -> None:
    path = project_dir(project_id) / "scene" / "scene.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(scene.model_dump_json(indent=2))
    tmp.replace(path)  # atomic: a crash never leaves a half-written export


def save_scene(
    project_id: str, scene: Scene, source: str, note: str | None = None
) -> int:
    """Store `scene` as the project's next version; return its number. `source` says what made
    it (editor, prompt, a pipeline stage); `note` is free text such as the prompt."""
    project_dir(project_id)  # validates the id
    for attempt in range(2):
        try:
            (version,) = _query(
                "INSERT INTO scene_versions (project_id, version, source, note, scene) "
                "SELECT %s, COALESCE(MAX(version), 0) + 1, %s, %s, CAST(%s AS {json}) "
                "FROM scene_versions WHERE project_id = %s RETURNING version",
                (project_id, source, note, scene.model_dump_json(), project_id),
            )[0]
            break
        except (
            Exception
        ) as e:  # two writers took the same number: the loser retries once
            if attempt or "duplicate" not in str(e).lower():
                raise
    _export(project_id, scene)
    return version


def load_scene(project_id: str) -> Scene:
    """The project's latest scene; an empty one if it has none yet."""
    rows = _query(
        "SELECT scene FROM scene_versions WHERE project_id = %s ORDER BY version DESC LIMIT 1",
        (project_id,),
    )
    if rows:
        return _scene(rows[0][0])
    legacy = project_dir(project_id) / "scene" / "scene.json"
    if legacy.is_file():  # saved before the store existed: import it as version 1
        scene = Scene.model_validate_json(legacy.read_text())
        save_scene(project_id, scene, "import", "scene/scene.json")
        return scene
    return Scene()


def scene_at(project_id: str, version: int) -> Scene | None:
    rows = _query(
        "SELECT scene FROM scene_versions WHERE project_id = %s AND version = %s",
        (project_id, version),
    )
    return _scene(rows[0][0]) if rows else None


def history(project_id: str) -> list[dict[str, Any]]:
    """Every version of the project's scene, oldest first, without the scenes themselves."""
    rows = _query(
        "SELECT version, created_at, source, note FROM scene_versions "
        "WHERE project_id = %s ORDER BY version",
        (project_id,),
    )
    return [
        {"version": v, "created_at": t.isoformat(), "source": s, "note": n}
        for v, t, s, n in rows
    ]


def load_meta(project_id: str) -> dict[str, Any]:
    """The project's editor settings; {} if none were saved."""
    rows = _query("SELECT meta FROM project_meta WHERE project_id = %s", (project_id,))
    return _json(rows[0][0]) if rows else {}


def update_meta(project_id: str, patch: dict[str, Any]) -> dict[str, Any]:
    """Merge `patch` into the project's settings and return them."""
    project_dir(project_id)  # validates the id
    # shortcut: read-merge-write without a row lock, so two patches at the same instant can lose
    # one; fine for one editor per project, use SELECT ... FOR UPDATE (Postgres) if that changes.
    with _session() as query:
        rows = query(
            "SELECT meta FROM project_meta WHERE project_id = %s", (project_id,)
        )
        meta = (_json(rows[0][0]) if rows else {}) | patch
        query(
            "INSERT INTO project_meta (project_id, meta) VALUES (%s, CAST(%s AS {json})) "
            "ON CONFLICT (project_id) DO UPDATE SET meta = excluded.meta, updated_at = now()",
            (project_id, json.dumps(meta)),
        )
    return meta


def delete_project(project_id: str) -> None:
    """Drop the project's scene history and settings."""
    project_dir(project_id)  # validates the id
    with _session() as query:
        query("DELETE FROM scene_versions WHERE project_id = %s", (project_id,))
        query("DELETE FROM project_meta WHERE project_id = %s", (project_id,))
