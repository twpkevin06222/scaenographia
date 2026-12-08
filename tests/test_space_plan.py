import re
import zlib
from datetime import date
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from scaenographia.design.ops import AddLight, AddWall, RenameRoom
from scaenographia.design.variants import resolve
from scaenographia.ichnographia.space_plan import space_plan_svgs, to_pdf
from scaenographia.scene import RoomAnchor, Scene, Wall
from scaenographia.scene.models import Light

FIXTURE = Path(__file__).parent / "fixtures" / "simple_apartment.json"
NS = {"s": "http://www.w3.org/2000/svg"}


@pytest.fixture
def base() -> Scene:
    return Scene.model_validate_json(FIXTURE.read_text())


def _sheets(r, **kw) -> list[ET.Element]:
    return [ET.fromstring(s) for s in space_plan_svgs(r, "Flat", "Option A", **kw)]


def _pdf_pages(pdf: bytes) -> int:
    """Page objects, looking inside the compressed object streams cairo writes."""
    chunks = [pdf]
    for m in re.finditer(rb"stream\r?\n(.*?)endstream", pdf, re.DOTALL):
        try:
            chunks.append(zlib.decompress(m.group(1)))
        except zlib.error:
            pass
    return sum(len(re.findall(rb"/Type\s*/Page\b(?!s)", c)) for c in chunks)


def test_sheets_are_valid_svg_on_paper(base):
    sheets = _sheets(resolve(base, []), day=date(2026, 12, 8))
    titles = [s.findtext("s:title", namespaces=NS) for s in sheets]
    assert titles == [
        f"Flat - Option A - {t}"
        for t in ("Furniture plan", "Finishes plan", "Lighting plan", "Room schedule")
    ]
    for s in sheets:
        assert (s.get("width"), s.get("height"), s.get("viewBox")) == (
            "420mm", "297mm", "0 0 420 297",
        )  # fmt: skip
    text = ET.tostring(sheets[0], encoding="unicode")
    assert "Living room" in text and "24.0 m²" in text and "1:50 @ A3" in text
    assert "2026-12-08" in text


def test_a_4_m_wall_measures_80_mm_at_1_to_50(base):
    wall = Wall(id="n4", a=(1, 1), b=(5, 1), thickness=0.1, height=2.7)
    r = resolve(base, [AddWall(wall=wall)])
    for scale, mm in ((50, 80), (100, 40)):
        plan = _sheets(r, scale=scale)[0].find("s:g[@class='plan']", NS)
        assert plan is not None
        k = float(re.findall(r"scale\(([\d.]+)\)", plan.get("transform", ""))[0])
        group = plan.find("s:g[@data-wall='n4']", NS)
        assert group is not None and group.findtext("s:text", namespaces=NS) == "4000"
        dim = group.find("s:path[@class='dim-line']", NS)
        assert dim is not None
        (x0, y0), (x1, y1) = [
            tuple(map(float, p.split())) for p in dim.get("d", "")[2:].split(" L ")
        ]
        assert ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5 * k == pytest.approx(mm)


def test_scale_falls_back_to_1_to_100_and_refuses_what_does_not_fit(base):
    r = resolve(base, [])
    assert "1:100 @ A4" in space_plan_svgs(r, "Flat", "A", paper="A4")[0]
    with pytest.raises(ValueError, match="does not fit A4 at 1:50"):
        space_plan_svgs(r, "Flat", "A", paper="A4", scale=50)


def test_finishes_lighting_and_escaping(base):
    light = Light(
        id="l1", kind="pendant", anchor=RoomAnchor(room_id="living", u=0.5, v=0.5)
    )
    r = resolve(
        base, [AddLight(light=light), RenameRoom(room_id="hall", label="Hall <&>")]
    )
    furniture, finishes, lighting, _ = space_plan_svgs(r, "Flat", "A")
    assert "Hall &lt;&amp;&gt;" in furniture
    oak = r.materials["wood-oak"]
    assert oak.base_color in finishes and f"floor: {oak.name}" in finishes
    assert "Pendant × 1" in lighting and lighting.count('class="light"') == 1


def test_pdf_has_a_page_per_sheet_and_a_warnings_appendix(base):
    r = resolve(base, [])
    assert r.warnings == []
    assert _pdf_pages(to_pdf(space_plan_svgs(r, "Flat", "A"))) == 4

    light = Light(
        id="hi",
        kind="pendant",
        height_m=9,
        anchor=RoomAnchor(room_id="living", u=0.5, v=0.5),
    )
    r = resolve(base, [AddLight(light=light)])
    assert r.warnings
    svgs = space_plan_svgs(r, "Flat", "A")
    assert len(svgs) == 5 and "light_above_ceiling" in svgs[-1]
    assert _pdf_pages(to_pdf(svgs)) == 5
