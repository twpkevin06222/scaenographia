"""Plan symbol and thumbnail from a normalized model (y up, front +z, centred, on the ground).

Symbol: an orthographic top-down silhouette, simplified, written as the catalogue's SVG
convention: a 100 x 100 box stretched to width x depth, front at the bottom edge, plus a front
marker. Thumbnail: a flat-shaded 3/4 view, drawn with the painter's algorithm (no GPU, no GL).
"""

import cv2
import numpy as np
import trimesh
from PIL import Image, ImageDraw
from shapely import Polygon
from shapely.ops import unary_union

RES = 256  # silhouette raster, pixels across the longer side
STROKE = "#333"


def _triangles(meshes: list[trimesh.Trimesh]) -> np.ndarray:
    return np.concatenate([m.triangles for m in meshes])


def silhouette(
    meshes: list[trimesh.Trimesh],
) -> tuple[list[Polygon], tuple[float, float, float, float]]:
    """Top-down outline in plan metres (x right, z down = towards the front), and its bounds."""
    tri = _triangles(meshes)[:, :, [0, 2]]  # x, z
    x0, z0 = tri[..., 0].min(), tri[..., 1].min()
    x1, z1 = tri[..., 0].max(), tri[..., 1].max()
    scale = (RES - 1) / max(x1 - x0, z1 - z0)
    w, h = round((x1 - x0) * scale) + 1, round((z1 - z0) * scale) + 1
    mask = np.zeros((h, w), np.uint8)
    px = np.round((tri - [x0, z0]) * scale).astype(np.int32)
    for t in px:  # one by one: fillPoly with many polygons cancels where they overlap
        cv2.fillConvexPoly(mask, t, 255)
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)
    )  # seal hairline gaps
    contours, hierarchy = cv2.findContours(
        mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )
    polys: list[Polygon] = []
    if hierarchy is not None:
        for i, c in enumerate(contours):
            if hierarchy[0][i][3] != -1 or len(c) < 3:
                continue  # holes are attached to their parent below
            holes = [
                contours[j][:, 0, :] / scale + [x0, z0]
                for j in range(len(contours))
                if hierarchy[0][j][3] == i and len(contours[j]) >= 3
            ]
            poly = Polygon(c[:, 0, :] / scale + [x0, z0], holes).buffer(0)
            if poly.area > 0:
                polys.append(poly)
    outline = unary_union(polys).simplify(0.01 * max(x1 - x0, z1 - z0))
    parts = list(getattr(outline, "geoms", [outline]))
    return [p for p in parts if isinstance(p, Polygon) and p.area > 0], (x0, z0, x1, z1)


def symbol_svg(meshes: list[trimesh.Trimesh]) -> str:
    polys, (x0, z0, x1, z1) = silhouette(meshes)
    sx, sz = 100 / (x1 - x0), 100 / (z1 - z0)

    def ring(coords) -> str:
        pts = [f"{(x - x0) * sx:.1f} {(z - z0) * sz:.1f}" for x, z in list(coords)[:-1]]
        return "M" + "L".join(pts) + "Z"

    d = "".join(
        ring(p.exterior.coords) + "".join(ring(h.coords) for h in p.interiors)
        for p in polys
    )
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100" preserveAspectRatio="none">'
        f'<path d="{d}" fill="#fff" fill-rule="evenodd" stroke="{STROKE}" stroke-width="2" '
        'vector-effect="non-scaling-stroke"/>'
        # front marker: a small notch pointing out of the front edge
        f'<path d="M44 92L50 99L56 92Z" fill="{STROKE}"/>'
        "</svg>"
    )


def _sample_texture(
    mesh: trimesh.Trimesh, visual: trimesh.visual.TextureVisuals
) -> np.ndarray | None:
    """Each face's base colour: the texture at the face's mean UV, times the colour factor."""
    material = visual.material
    image = getattr(material, "baseColorTexture", None) or getattr(
        material, "image", None
    )
    if image is None or visual.uv is None or len(visual.uv) != len(mesh.vertices):
        return None
    tex = np.asarray(image.convert("RGB"), float)
    uv = visual.uv[mesh.faces].mean(axis=1) % 1.0
    h, w = tex.shape[:2]
    px = tex[((1 - uv[:, 1]) * (h - 1)).astype(int), (uv[:, 0] * (w - 1)).astype(int)]
    factor = getattr(material, "baseColorFactor", None)
    if factor is not None:
        px = px * (
            np.asarray(factor, float)[:3] / 255
            if np.max(factor) > 1
            else np.asarray(factor, float)[:3]
        )
    return px


def _face_colours(mesh: trimesh.Trimesh) -> np.ndarray:
    try:
        visual = mesh.visual
        if isinstance(visual, trimesh.visual.TextureVisuals):
            texture = _sample_texture(mesh, visual)
            if texture is not None:
                return texture
            visual = visual.to_color()
        colours = np.asarray(visual.face_colors, float)[:, :3]  # type: ignore[union-attr]
        if len(colours) == len(mesh.faces):
            return colours
    # an odd material: fall back to grey rather than fail the thumbnail
    except (AttributeError, IndexError, TypeError, ValueError):
        pass
    return np.full((len(mesh.faces), 3), 190.0)


def thumbnail(meshes: list[trimesh.Trimesh], size: int = 256) -> Image.Image:
    """A 3/4 view from front-right and above, flat-shaded, on a transparent background."""
    eye = np.array([1.0, 0.8, 1.3])
    f = -eye / np.linalg.norm(eye)  # view direction
    r = np.cross(f, [0, 1, 0])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    light = np.array([0.4, 1.0, 0.6])
    light /= np.linalg.norm(light)

    tris, cols = [], []
    for m in meshes:
        n = m.face_normals
        keep = n @ f < 0  # facing the camera
        shade = 0.4 + 0.6 * np.clip(n[keep] @ light, 0, 1)
        tris.append(m.triangles[keep])
        cols.append(_face_colours(m)[keep] * shade[:, None])
    tri, col = np.concatenate(tris), np.concatenate(cols)
    xy = np.stack([tri @ r, -(tri @ u)], -1)  # screen: x right, y down
    depth = (tri @ f).mean(1)
    lo, hi = xy.reshape(-1, 2).min(0), xy.reshape(-1, 2).max(0)
    ss = 2  # supersample
    scale = (size * ss * 0.9) / max(*(hi - lo), 1e-9)
    offset = (size * ss - (hi - lo) * scale) / 2
    px = (xy - lo) * scale + offset
    img = Image.new("RGBA", (size * ss, size * ss), (255, 255, 255, 0))
    draw = ImageDraw.Draw(img)
    for i in np.argsort(-depth):  # far to near
        c = tuple(int(v) for v in np.clip(col[i], 0, 255))
        draw.polygon([tuple(p) for p in px[i]], fill=(*c, 255))
    return img.resize((size, size), Image.Resampling.LANCZOS)
