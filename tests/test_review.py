"""Review: comments pinned to positions or objects, pins on the space plan, the static bundle."""

import json
import re
import uuid
import zipfile
from datetime import datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from scaenographia import variant_store
from scaenographia.api.main import app
from scaenographia.design.anchors import annotation_at
from scaenographia.design.ops import (
    AddAnnotation,
    OpError,
    RemoveObject,
    UpdateAnnotation,
)
from scaenographia.design.variants import resolve
from scaenographia.export.review import review_bundle
from scaenographia.ichnographia.space_plan import space_plan_svgs
from scaenographia.render.passes import RenderOutput
from scaenographia.scene import Scene
from scaenographia.scene.models import Annotation
from scaenographia.storage import project_dir

FIXTURE = Path(__file__).parent / "fixtures" / "simple_apartment.json"
ON_SOFA = AddAnnotation(annotation=Annotation(id="c-sofa", position=(1, 1), text="Smaller <sofa> & table?", object_id="sofa"))  # fmt: skip


@pytest.fixture
def base() -> Scene:
    return Scene.model_validate_json(FIXTURE.read_text())


def test_comment_follows_its_object_then_falls_back(base):
    r = resolve(base, [ON_SOFA])
    pose = r.poses["sofa"]
    assert annotation_at(r.scene.annotations[-1], r.poses) == (pose.x, pose.y)
    r = resolve(base, [ON_SOFA, RemoveObject(object_id="sofa")])
    assert annotation_at(r.scene.annotations[-1], r.poses) == (
        1,
        1,
    )  # kept, at its own spot
    with pytest.raises(OpError, match="ghost"):
        resolve(
            base,
            [
                AddAnnotation(
                    annotation=Annotation(
                        id="c2", position=(0, 0), text="x", object_id="ghost"
                    )
                )
            ],
        )


def test_pins_only_on_the_review_furniture_plan(base):
    r = resolve(
        base, [ON_SOFA, UpdateAnnotation(annotation_id="c-sofa", status="resolved")]
    )
    plain = space_plan_svgs(r, "Flat", "A")
    pinned = space_plan_svgs(r, "Flat", "A", comments=True)
    assert all('class="comment' not in s for s in plain)
    assert (
        pinned[0].count('class="comment') == 2
    )  # the fixture's comment and the sofa one
    assert (
        'class="comment resolved"' in pinned[0]
        and "Smaller &lt;sofa&gt; &amp; table?" in pinned[0]
    )
    assert all('class="comment' not in s for s in pinned[1:])


def _output(
    root: Path, rid: str, oid: str, approved: bool, room: str | None = "living"
) -> RenderOutput:
    img = root / "renders" / rid / "outputs" / f"{oid}.png"
    img.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (16, 16), "#888").save(img)
    return RenderOutput(
        id=oid, render_id=rid, variant_id="v", room_id=room, image=str(img.relative_to(root)),
        backend="flux2_klein4b", model="m", seed=1, prompt="p", negative_prompt="", strengths={},
        lighting=None, extra_text="", reference=None, style_lock=None, approved=approved,
        created=datetime(2026, 12, 1),
    )  # fmt: skip


def test_bundle_is_static_and_self_contained(base, tmp_path):
    r = resolve(base, [ON_SOFA])
    outputs = [_output(tmp_path, "r1", "1", True), _output(tmp_path, "r1", "2", False)]
    zipped = review_bundle(
        r, "Flat", "Option A", tmp_path, outputs, tmp_path / "out" / "review"
    )
    names = set(zipfile.ZipFile(zipped).namelist())
    assert {
        "review/index.html",
        "review/sheets/1.svg",
        "review/renders/r1-1.png",
    } <= names
    assert (
        "review/renders/r1-2.png" not in names
    )  # approved ones only, once any is approved
    html = (tmp_path / "out" / "review" / "index.html").read_text()
    assert "Smaller &lt;sofa&gt; &amp; table?" in html and "sofa, Living room" in html
    assert "2 open comments" in html
    assert "<script" not in html and "http" not in html.replace(
        '"http://www.w3.org', ""
    )
    for src in re.findall(r'src="([^"]+)"', html):  # every link resolves offline
        assert (tmp_path / "out" / "review" / src).is_file()

    # nothing approved: every render goes in
    zipped = review_bundle(
        r,
        "Flat",
        "Option A",
        tmp_path,
        [_output(tmp_path, "r2", "1", False, None)],
        tmp_path / "out" / "review",
    )
    assert "review/renders/r2-1.png" in zipfile.ZipFile(zipped).namelist()
    assert (
        "review/renders/r1-1.png" not in zipfile.ZipFile(zipped).namelist()
    )  # rebuilt, not appended


def test_api_review_zip(tmp_path, monkeypatch, base):
    monkeypatch.setenv("SCAENOGRAPHIA_DATA", str(tmp_path))
    pid = uuid.uuid4().hex
    project_dir(pid).mkdir()
    (project_dir(pid) / "project.json").write_text(json.dumps({"name": "Flat"}))
    variant_store.save_base(pid, base)
    v = variant_store.create(pid, "Option A", 1)
    res = TestClient(app).get(f"/projects/{pid}/variants/{v.id}/review.zip")
    assert res.status_code == 200 and res.headers["content-type"] == "application/zip"
    assert (project_dir(pid) / "exports" / f"review-{v.id}" / "index.html").is_file()
