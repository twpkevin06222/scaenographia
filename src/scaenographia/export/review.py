"""A static review bundle for a client: one folder (and its zip) with index.html, the space-plan
sheets (comments pinned and numbered on the furniture plan), the variant's renders and the
comment list. Plain HTML and relative links, no script or server: it opens offline anywhere.

Renders: the variant's approved ones; if none is approved yet, all of them.
"""

import shutil
from datetime import date
from html import escape
from pathlib import Path

from shapely import Point, Polygon

from scaenographia.design.anchors import annotation_at
from scaenographia.ichnographia.space_plan import space_plan_svgs
from scaenographia.render.passes import RenderOutput
from scaenographia.scene.resolved import ResolvedScene

CSS = """
body { font: 15px/1.5 system-ui, sans-serif; margin: 0 auto; max-width: 1200px; padding: 24px; color: #222; }
h1 { margin: 0; } .sub { color: #666; margin: 0 0 24px; }
.sheets img, .renders img { width: 100%; border: 1px solid #ddd; background: #fff; }
.renders { display: grid; grid-template-columns: repeat(auto-fill, minmax(340px, 1fr)); gap: 16px; }
figure { margin: 0 0 16px; } figcaption { color: #555; font-size: 13px; }
table { border-collapse: collapse; width: 100%; } td, th { border-bottom: 1px solid #ddd; padding: 6px 8px; text-align: left; vertical-align: top; }
.pin { display: inline-block; min-width: 22px; border-radius: 11px; color: #fff; text-align: center; background: #e07020; }
.resolved .pin { background: #9a9a9a; } .resolved td { color: #888; }
"""


def _where(r: ResolvedScene, x: float, y: float, object_id: str | None) -> str:
    obj = next((o for o in r.scene.objects if o.id == object_id), None)
    room = next(
        (
            room.label
            for room in r.rooms
            if room.polygon
            and Polygon(room.polygon.exterior, room.polygon.holes).covers(Point(x, y))
        ),
        "outside the rooms",
    )
    return f"{obj.category.replace('_', ' ')}, {room}" if obj else room


def review_bundle(
    r: ResolvedScene,
    project: str,
    variant: str,
    root: Path,
    renders: list[RenderOutput],
    out: Path,
) -> Path:
    """Write the bundle to the folder `out` (replacing it) and return its zip beside it.
    root: the project folder the renders' image paths are relative to."""
    shutil.rmtree(out, ignore_errors=True)
    (out / "sheets").mkdir(parents=True)
    (out / "renders").mkdir()
    sheets = space_plan_svgs(
        r, project, variant, revision=str(date.today()), comments=True
    )
    for i, svg in enumerate(sheets, 1):
        (out / "sheets" / f"{i}.svg").write_text(svg)

    approved = [o for o in renders if o.approved]
    rooms = {room.id: room.label for room in r.rooms}
    figures: list[str] = []
    for o in sorted(
        approved or renders, key=lambda o: (rooms.get(o.room_id or "", "~"), o.created)
    ):
        src = root / o.image
        if not src.is_file():
            continue
        name = f"{o.render_id}-{o.id}{src.suffix}"
        shutil.copyfile(src, out / "renders" / name)
        caption = rooms.get(o.room_id or "", "Whole house")
        figures.append(
            f'<figure><a href="renders/{name}"><img src="renders/{name}" alt="{escape(caption)}"></a>'
            f"<figcaption>{escape(caption)}{' · approved' if o.approved else ''}</figcaption></figure>"
        )

    rows: list[str] = []
    for i, a in enumerate(r.scene.annotations, 1):
        x, y = annotation_at(a, r.poses)
        rows.append(
            f'<tr class="{a.status}"><td><span class="pin">{i}</span></td><td>{escape(a.text)}</td>'
            f"<td>{escape(_where(r, x, y, a.object_id))}</td><td>{a.status}</td></tr>"
        )
    open_count = sum(a.status == "open" for a in r.scene.annotations)

    title = f"{project} · {variant}"
    sheet_html = "".join(
        f'<figure><a href="sheets/{i}.svg"><img src="sheets/{i}.svg" alt="Sheet {i}"></a></figure>'
        for i in range(1, len(sheets) + 1)
    )
    comments = (
        "<table><tr><th>#</th><th>Comment</th><th>Where</th><th>Status</th></tr>"
        + "".join(rows)
        + "</table>"
        if rows
        else "<p>No comments.</p>"
    )
    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)}</title><style>{CSS}</style></head><body>
<h1>{escape(project)}</h1>
<p class="sub">{escape(variant)} · review of {date.today():%d %B %Y} · {open_count} open comment{"" if open_count == 1 else "s"}</p>
<h2>Comments</h2>{comments}
<h2>Concept renders</h2>{f'<div class="renders">{"".join(figures)}</div>' if figures else "<p>No renders yet.</p>"}
<h2>Space plan</h2><div class="sheets">{sheet_html}</div>
</body></html>
"""
    (out / "index.html").write_text(html)
    return Path(shutil.make_archive(str(out), "zip", out.parent, out.name))
