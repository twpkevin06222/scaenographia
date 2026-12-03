"""On-disk layout: data/<project_id>/{inputs,frames,recon,layout,scene}/."""

import os
import re
from pathlib import Path

SUBDIRS = ("inputs", "frames", "recon", "layout", "scene")
PROJECT_ID = re.compile(r"^[0-9a-f]{32}$")


def data_root() -> Path:
    default = Path(__file__).resolve().parents[2] / "data"
    return Path(os.environ.get("SCAENOGRAPHIA_DATA", default))


def project_dir(project_id: str) -> Path:
    # Validated here so a crafted id can never point outside data/.
    if not PROJECT_ID.fullmatch(project_id):
        raise ValueError(f"invalid project id {project_id!r}")
    return data_root() / project_id


def find_input(project_id: str, stem: str) -> Path | None:
    """The uploaded input named <stem>.<ext>, e.g. inputs/video.mp4."""
    return next(
        iter(sorted((project_dir(project_id) / "inputs").glob(f"{stem}.*"))), None
    )
