"""Write the scene JSON Schema and generate TypeScript types for the web app.

Usage: uv run python -m scaenographia.scene.export_schema
"""

import json
import subprocess
from pathlib import Path

from pydantic import BaseModel

from scaenographia.design.variants import Variant
from scaenographia.scene import legacy
from scaenographia.scene.models import Model, Project
from scaenographia.scene.resolved import ResolvedScene

TYPES_DIR = Path(__file__).resolve().parents[3] / "web" / "src" / "types"


def _for_json2ts(node, keep_title: bool = False):
    """Rewrite pydantic's schema into the dialect json2ts understands.

    prefixItems (2020-12 tuples) -> items array (draft-07 tuples), else tuples become unknown[];
    field titles dropped, else every field gets its own named alias (Id1, Height1, ...).
    """
    if isinstance(node, list):
        return [_for_json2ts(n) for n in node]
    if not isinstance(node, dict):
        return node
    out = {}
    for key, value in node.items():
        if key == "title" and not keep_title:
            continue
        if key == "prefixItems":
            out["items"] = _for_json2ts(value)
        elif key == "$defs":
            out[key] = {
                name: _for_json2ts(d, keep_title=True) for name, d in value.items()
            }
        elif key == "properties":  # keys here are field names, never schema keywords
            out[key] = {name: _for_json2ts(d) for name, d in value.items()}
        else:
            out[key] = _for_json2ts(value)
    return out


class SceneTypes(Model):
    """Root that pulls every type the web app reads into one schema."""

    project: Project
    resolved: ResolvedScene
    variant: Variant


def export(root: type[BaseModel], stem: str) -> None:
    schema_path = TYPES_DIR / f"{stem}.schema.json"
    schema_path.write_text(
        json.dumps(
            _for_json2ts(root.model_json_schema(mode="serialization"), keep_title=True),
            indent=2,
        )
        + "\n"
    )
    subprocess.run(
        [
            "pnpm",
            "dlx",
            "--package=json-schema-to-typescript@15",
            "json2ts",
            "--input",
            str(schema_path),
            "--output",
            str(TYPES_DIR / f"{stem}.ts"),
            "--additionalProperties=false",
        ],
        check=True,
    )
    print(f"wrote {schema_path} and {TYPES_DIR / f'{stem}.ts'}")


def main() -> None:
    TYPES_DIR.mkdir(parents=True, exist_ok=True)
    export(SceneTypes, "scene")
    # TODO: the web app still edits the legacy scene; drop this once it reads ResolvedScene.
    export(legacy.Project, "legacy_scene")


if __name__ == "__main__":
    main()
