"""Write the scene JSON Schema and generate TypeScript types for the web app.

Usage: uv run python -m scaenographia.scene.export_schema
"""

import json
import subprocess
from pathlib import Path

from scaenographia.scene.models import Project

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


def main() -> None:
    TYPES_DIR.mkdir(parents=True, exist_ok=True)
    schema_path = TYPES_DIR / "scene.schema.json"
    schema_path.write_text(
        json.dumps(
            _for_json2ts(
                Project.model_json_schema(mode="serialization"), keep_title=True
            ),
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
            str(TYPES_DIR / "scene.ts"),
            "--additionalProperties=false",
        ],
        check=True,
    )
    print(f"wrote {schema_path} and {TYPES_DIR / 'scene.ts'}")


if __name__ == "__main__":
    main()
