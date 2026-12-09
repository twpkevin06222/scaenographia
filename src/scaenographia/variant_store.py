"""Base scenes and variants on disk, under data/<project_id>/:

- bases/<n>.json: as-built scenes, numbered from 1 and never changed once written;
- variants/<id>.jsonl: a variant (header line, then one op per line; see design/variants.py);
- variants/<id>.redo.jsonl: ops undone since the last new op, most recent last.

shortcut: no locking, so two writers to one variant at once can lose an op; fine for one
editor per project, add a per-variant lock if several clients edit together.
"""

import re
import uuid
from collections.abc import Sequence
from pathlib import Path

from scaenographia.design.ops import Op
from scaenographia.design.variants import (
    SavedView,
    Variant,
    append_op,
    load_variant,
    save_variant,
)
from scaenographia.scene.models import Scene
from scaenographia.storage import project_dir

VARIANT_ID = re.compile(r"^[0-9a-f]{32}$")


def _bases(project_id: str) -> Path:
    path = project_dir(project_id) / "bases"
    path.mkdir(parents=True, exist_ok=True)
    return path


def base_versions(project_id: str) -> list[int]:
    return sorted(
        int(p.stem) for p in _bases(project_id).glob("*.json") if p.stem.isdigit()
    )


def save_base(project_id: str, scene: Scene) -> int:
    for _ in range(10):
        n = max(base_versions(project_id), default=0) + 1
        try:
            with (_bases(project_id) / f"{n}.json").open(
                "x"
            ) as f:  # "x": never overwrite
                f.write(scene.model_dump_json(indent=1))
            return n
        except FileExistsError:  # another writer took n
            continue
    raise RuntimeError("could not allocate a base version")


def load_base(project_id: str, version: int) -> Scene:
    path = _bases(project_id) / f"{version}.json"
    if not path.is_file():
        raise KeyError(f"no base version {version}")
    return Scene.model_validate_json(path.read_text())


def _path(project_id: str, variant_id: str, suffix: str = ".jsonl") -> Path:
    if not VARIANT_ID.fullmatch(variant_id):  # never let an id point outside variants/
        raise KeyError(f"no variant {variant_id!r}")
    folder = project_dir(project_id) / "variants"
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{variant_id}{suffix}"


def get(project_id: str, variant_id: str) -> Variant:
    path = _path(project_id, variant_id)
    if not path.is_file():
        raise KeyError(f"no variant {variant_id!r}")
    return load_variant(path)


def list_variants(project_id: str) -> list[Variant]:
    folder = project_dir(project_id) / "variants"
    paths = sorted(folder.glob("*.jsonl")) if folder.is_dir() else []
    return [load_variant(p) for p in paths if not p.name.endswith(".redo.jsonl")]


def create(
    project_id: str, name: str, base_version: int, ops: Sequence[Op] = (),
    views: Sequence[SavedView] = (),
) -> Variant:  # fmt: skip
    load_base(project_id, base_version)  # must exist
    v = Variant(
        id=uuid.uuid4().hex, name=name, base_version=base_version, ops=list(ops),
        views=list(views),
    )  # fmt: skip
    save_variant(v, _path(project_id, v.id))
    return v


def rename(project_id: str, variant_id: str, name: str) -> Variant:
    v = get(project_id, variant_id)
    v.name = name
    save_variant(v, _path(project_id, variant_id))
    return v


def set_views(project_id: str, variant_id: str, views: Sequence[SavedView]) -> Variant:
    v = get(project_id, variant_id)
    v.views = list(views)
    save_variant(v, _path(project_id, variant_id))
    return v


def rebase(project_id: str, variant_id: str, base_version: int) -> Variant:
    """Point the variant at another base; its ops are unchanged (the caller checks they replay)."""
    load_base(project_id, base_version)  # must exist
    v = get(project_id, variant_id)
    v.base_version = base_version
    save_variant(v, _path(project_id, variant_id))
    return v


def delete(project_id: str, variant_id: str) -> None:
    get(project_id, variant_id)
    _path(project_id, variant_id).unlink()
    _path(project_id, variant_id, ".redo.jsonl").unlink(missing_ok=True)


def push(project_id: str, variant_id: str, ops: Sequence[Op]) -> Variant:
    """Append ops; a new edit discards whatever could have been redone."""
    get(project_id, variant_id)
    path = _path(project_id, variant_id)
    for op in ops:
        append_op(path, op)
    _path(project_id, variant_id, ".redo.jsonl").unlink(missing_ok=True)
    return get(project_id, variant_id)


def _redo_stack(project_id: str, variant_id: str) -> tuple[Path, Variant]:
    """The redo file seen as a variant (an empty header plus ops), so it shares the JSONL code."""
    path = _path(project_id, variant_id, ".redo.jsonl")
    if not path.is_file():
        save_variant(Variant(id=variant_id, name="redo", base_version=0), path)
    return path, load_variant(path)


def undo(project_id: str, variant_id: str) -> Variant | None:
    """Move the last op to the redo stack; None if there is nothing to undo."""
    v = get(project_id, variant_id)
    if not v.ops:
        return None
    op = v.ops.pop()
    redo_path, _ = _redo_stack(project_id, variant_id)
    append_op(redo_path, op)
    save_variant(v, _path(project_id, variant_id))
    return v


def redo(project_id: str, variant_id: str) -> Variant | None:
    """Re-apply the most recently undone op; None if there is none."""
    get(project_id, variant_id)
    redo_path, stack = _redo_stack(project_id, variant_id)
    if not stack.ops:
        return None
    op = stack.ops.pop()
    save_variant(stack, redo_path)
    append_op(_path(project_id, variant_id), op)
    return get(project_id, variant_id)
