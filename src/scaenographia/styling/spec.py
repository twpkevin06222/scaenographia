"""Reference photos (and text) -> StyleSpec, read by the local VLM. It describes the look per
role in words and colours; styling/mapper.py then picks materials, so the VLM never sees ids."""

from pathlib import Path
from typing import Any

from scaenographia.prompting.client import extract_json, user_message
from scaenographia.scene.models import ROLES, StyleSpec

PROMPT = """Describe the interior style these photos show{text} as a spec a designer could
follow in another house. Give 3-6 palette colours (most used first) as #rrggbb, sampled from the
photos. For each of these surface roles you can see or infer, give the material kind, its
colour (#rrggbb, as seen), finish and pattern: {roles}. Add the furniture language (forms,
woods, legs, fabrics), mood tags and lighting hints (colour temperature, direct or indirect).
Never name products or brands."""


def describe_style(images: list[Path], text: str = "", client: Any = None) -> StyleSpec:
    words = f', with this brief: "{text.strip()}"' if text.strip() else ""
    spec = extract_json(
        [user_message(PROMPT.format(text=words, roles=", ".join(ROLES)), list(images))],
        StyleSpec,
        client,
    )
    seen: set[str] = set()
    spec.roles = [r for r in spec.roles if not (r.role in seen or seen.add(r.role))]
    spec.palette = spec.palette[:6]
    return spec
