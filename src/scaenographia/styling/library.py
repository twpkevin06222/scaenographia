"""The material and style libraries: curated files in assets/ (tracked), plus the textured
materials scripts/fetch_materials.py puts in assets/materials.local.json (gitignored, files under
assets/materials/). A scene adds its own (exact colours the mapper made, styles from photos)."""

import json
from functools import cache
from pathlib import Path

from scaenographia.objects.catalog import ASSETS, ROOT
from scaenographia.scene.models import Material, Scene, Style
from scaenographia.storage import project_dir

MATERIALS = ASSETS / "materials.json"
LOCAL_MATERIALS = ASSETS / "materials.local.json"
STYLES = ASSETS / "styles.json"
DEFAULT_STYLE = "default"


def _entries(path: Path) -> dict[str, dict[str, object]]:
    if not path.exists():
        return {}
    return {
        k: v for k, v in json.loads(path.read_text()).items() if not k.startswith("_")
    }


@cache
def _materials(stamps: tuple[tuple[str, float], ...]) -> dict[str, Material]:
    out: dict[str, Material] = {}
    for path, _ in stamps:
        for k, v in _entries(Path(path)).items():
            out.setdefault(k, Material.model_validate(v))  # curated ids win
    return out


def _stamp(*paths: Path) -> tuple[tuple[str, float], ...]:
    """The files and their mtimes: the cache key, so an edited or fetched file is reread."""
    return tuple((str(p), p.stat().st_mtime if p.exists() else 0.0) for p in paths)


def load_materials() -> dict[str, Material]:
    return dict(_materials(_stamp(MATERIALS, LOCAL_MATERIALS)))


@cache
def _styles(stamps: tuple[tuple[str, float], ...]) -> dict[str, Style]:
    return {k: Style.model_validate(v) for k, v in _entries(Path(stamps[0][0])).items()}


def load_styles() -> dict[str, Style]:
    return dict(_styles(_stamp(STYLES)))


def materials_for(scene: Scene) -> dict[str, Material]:
    """The library plus the scene's own materials (a scene's copy of an id wins)."""
    return load_materials() | {m.id: m for m in scene.materials}


def styles_for(scene: Scene) -> dict[str, Style]:
    return load_styles() | {s.id: s for s in scene.styles}


def texture_file(path: str) -> Path:
    """A material map's file: repo-relative (assets/...), or projects/<id>/artifacts/<path> for a
    project's own textures (baked ones), which is also their URL under the API."""
    parts = path.split("/")
    if len(parts) > 3 and parts[0] == "projects" and parts[2] == "artifacts":
        root = project_dir(parts[1]).resolve()
        f = root.joinpath(*parts[3:]).resolve()
        if not f.is_relative_to(root):
            raise ValueError(f"texture {path!r} is outside its project")
        return f
    return ROOT / path
