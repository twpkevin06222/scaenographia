"""Render a scene JSON as a floor plan image (black walls, door gaps with swing arcs, windows as
three thin lines), at 1 px = 1 cm with a margin. Makes the floor plan fixture for the segmenter:

    uv run python scripts/render_plan.py tests/fixtures/legacy_apartment.json tests/fixtures/legacy_apartment.png
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from scaenographia.scene.legacy import Scene

PX_PER_M, MARGIN = 100, 60


def render(scene: Scene) -> Image.Image:
    xs = [p for w in scene.walls for p in (w.a[0], w.b[0])]
    ys = [p for w in scene.walls for p in (w.a[1], w.b[1])]
    size = (
        round((max(xs) - min(xs)) * PX_PER_M) + 2 * MARGIN,
        round((max(ys) - min(ys)) * PX_PER_M) + 2 * MARGIN,
    )
    origin = np.array([min(xs), min(ys)])
    px = lambda p: tuple((np.asarray(p) - origin) * PX_PER_M + MARGIN)
    img = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(img)
    walls = {w.id: w for w in scene.walls}

    def band(
        w, s0, s1, half
    ):  # rectangle along wall w from s0 to s1 metres, half-thickness `half`
        a, b = np.array(w.a), np.array(w.b)
        d = (b - a) / np.linalg.norm(b - a)
        n = np.array([-d[1], d[0]])
        p0, p1 = a + d * s0, a + d * s1
        return [
            px(p0 + n * half),
            px(p1 + n * half),
            px(p1 - n * half),
            px(p0 - n * half),
        ]

    for w in scene.walls:  # extend by half the thickness so corners close
        draw.polygon(
            band(w, -w.thickness / 2, w.length + w.thickness / 2, w.thickness / 2),
            fill="black",
        )
    for o in scene.openings:
        w = walls[o.wall_id]
        draw.polygon(
            band(w, o.offset, o.offset + o.width, w.thickness / 2 + 0.01), fill="white"
        )
        a, b = np.array(w.a), np.array(w.b)
        d = (b - a) / w.length
        n = np.array([-d[1], d[0]])
        if o.type == "window":
            for off in (-w.thickness / 2, 0.0, w.thickness / 2):
                p0, p1 = (
                    a + d * o.offset + n * off,
                    a + d * (o.offset + o.width) + n * off,
                )
                draw.line([px(p0), px(p1)], fill="black", width=2)
        else:  # door leaf + quarter-circle swing, on the +n side
            hinge = a + d * o.offset + n * w.thickness / 2
            leaf = hinge + n * o.width
            draw.line([px(hinge), px(leaf)], fill="black", width=2)
            r = o.width * PX_PER_M
            cx, cy = px(hinge)
            start = np.degrees(np.arctan2(*(n[::-1])))
            end = np.degrees(np.arctan2(*(d[::-1])))
            lo, hi = (
                sorted((start, end))
                if abs(start - end) <= 180
                else sorted((start, end))[::-1]
            )
            draw.arc([cx - r, cy - r, cx + r, cy + r], lo, hi, fill="black", width=1)
    return img


if __name__ == "__main__":
    src, dst = map(Path, sys.argv[1:3])
    render(Scene.model_validate_json(src.read_text())).save(dst)
    print(f"wrote {dst}")
