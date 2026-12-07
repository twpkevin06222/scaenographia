"""The furniture catalogue: curated entries in assets/catalog.json (tracked) plus what this machine
added (fetched starter models, objects retrieved, generated or imported from references) in
assets/catalog.local.json (gitignored, with its files under assets/local/).

Entry ids are catalogue keys; an entry's category defaults to its key, so the curated
category-keyed entries keep working. Sizes are metres: width (local x), depth (local y in plan,
+z in glTF; the front faces it), height.
"""

import json
import os
import tempfile
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[3]
ASSETS = ROOT / "assets"
CATALOG = ASSETS / "catalog.json"
LOCAL = ASSETS / "local"
LOCAL_CATALOG = ASSETS / "catalog.local.json"


class Provenance(BaseModel):
    reference_image: str | None = None  # "<project_id>/<reference id>"
    model: str | None = (
        None  # what made or found it: checkpoint, retrieval score, source URL
    )
    seed: int | None = None
    retrieved_from: str | None = None  # the catalogue entry a retrieval matched
    score: float | None = None


class CatalogItem(BaseModel):
    glb: str
    size: tuple[float, float, float]
    # Gap in front of what it faces, for pieces that sit close (a coffee table before a sofa);
    # without it, facing tries comfortable viewing distances, farthest first (a sofa before a TV).
    facing_distance: float | None = None
    category: str | None = None  # None: the entry's key is its category
    symbol: str | None = None
    thumbnail: str | None = None
    style_tags: list[str] = Field(default_factory=list)
    source: Literal["curated", "retrieved", "generated", "imported"] = "curated"
    provenance: Provenance | None = None
    licence: str | None = None


def _read(path: Path) -> dict[str, CatalogItem]:
    if not path.exists():
        return {}
    raw = json.loads(path.read_text())
    return {
        k: CatalogItem.model_validate(v)
        for k, v in raw.items()
        if not k.startswith("_")
    }


def load_catalog(
    path: Path = CATALOG, local: Path | None = None
) -> dict[str, CatalogItem]:
    """Curated entries, then local ones (a local entry never replaces a curated id)."""
    items = _read(path)
    # looked up at call time, so a test can point it at a temporary file
    for k, v in _read(local or LOCAL_CATALOG).items():
        items.setdefault(k, v)
    return items


def category_of(item_id: str, item: CatalogItem) -> str:
    return item.category or item_id


def categories(catalog: dict[str, CatalogItem]) -> list[str]:
    return sorted({category_of(k, v) for k, v in catalog.items()})


def find_category(
    catalog: dict[str, CatalogItem], category: str
) -> tuple[str, CatalogItem] | None:
    """The entry to use for a category: the curated one keyed by it, else the first match."""
    if category in catalog:
        return category, catalog[category]
    return next(
        ((k, v) for k, v in catalog.items() if category_of(k, v) == category), None
    )


def register(item_id: str, item: CatalogItem, path: Path | None = None) -> None:
    """Add or replace a local entry; written atomically so a reader never sees half a file."""
    path = path or LOCAL_CATALOG
    raw = json.loads(path.read_text()) if path.exists() else {}
    raw[item_id] = item.model_dump(mode="json", exclude_none=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".json")
    with os.fdopen(fd, "w") as f:
        json.dump(raw, f, indent=1)
    os.replace(tmp, path)
