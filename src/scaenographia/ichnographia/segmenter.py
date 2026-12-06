"""Floor plan image -> scene.json draft with the CubiCasa5k model (third_party/CubiCasa5k).

Inference follows upstream samples.ipynb: 4-rotation test-time augmentation, then upstream
`get_polygons` turns heatmaps + segmentation into wall and opening polygons. `to_scene` turns
those into the scene schema: wall rectangles -> centre lines + thickness, door/window rectangles
-> openings on the wall they sit in, faces enclosed by the walls -> rooms labelled by the model.

Plans are first resized so drawn walls are ~16 px thick (`normalise_scale`): the model reads walls
of that size reliably and fails on much thicker ones, whatever the image resolution.

Coordinates follow the plan editor: image top-left is the origin, y points down the image
(north = -y), and `metres_per_px` (default 0.01, the editor's default before calibration) scales
pixels to metres. The user's reference-line calibration then rescales the draft.
"""

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from shapely.geometry import LineString
from shapely.ops import polygonize, unary_union
from skimage import draw

from scaenographia.scene.legacy import Opening, Room, Scene, Wall

ROOT = Path(__file__).resolve().parents[3]
# Non-commercial (CC-BY-NC-4.0, like all of CubiCasa5k); see third_party/LICENSES.md.
CHECKPOINT_URL = "https://drive.google.com/file/d/1gRB7ez1e4H7a9Y09lLqRuna0luZO5VRK"
CHECKPOINT_SHA256 = "dd20b4e1bf1d670f2125107b079df06958b1ccd36e49a464ab739aeb00b8e7a2"
ROOM_CLASSES = ["Background", "Outdoor", "Wall", "Kitchen", "Living Room", "Bed Room", "Bath",
                "Entry", "Railing", "Storage", "Garage", "Undefined"]  # fmt: skip
WALL, RAILING, WINDOW, DOOR = 2, 8, 1, 2  # upstream class ids (rooms / icons)
N_CLASSES, SPLIT = 44, [21, 12, 11]  # heatmaps, rooms, icons
PAD = 64  # pad inputs to a multiple of this so the hourglass' pooling and upsampling line up


def checkpoint() -> Path:
    return Path(
        os.environ.get(
            "FLOORPLAN_CHECKPOINT",
            ROOT / "checkpoints/cubicasa5k/model_best_val_loss_var.pkl",
        )
    )


def load_model():
    import torch
    from floortrans.models.hg_furukawa_original import hg_furukawa_original

    path = checkpoint()
    if not path.exists():
        raise RuntimeError(
            f"CubiCasa5k weights not found at {path}: download them from {CHECKPOINT_URL}"
        )
    # Built directly: upstream get_model() also loads its init weights from a cwd-relative path,
    # which the checkpoint overwrites anyway.
    model = hg_furukawa_original(n_classes=51)
    model.conv4_ = torch.nn.Conv2d(256, N_CLASSES, bias=True, kernel_size=1)
    model.upsample = torch.nn.ConvTranspose2d(
        N_CLASSES, N_CLASSES, kernel_size=4, stride=4
    )
    state = torch.load(path, map_location="cpu", weights_only=True)["model_state"]
    model.load_state_dict(state)
    return model.eval().to("cuda" if torch.cuda.is_available() else "cpu")


def predict(model, rgb: np.ndarray, threshold: float = 0.2):
    """(H, W, 3) uint8 image -> (wall/opening polygons, their types, per-pixel room class map)."""
    import torch
    from floortrans import post_prosessing
    from floortrans.loaders.augmentations import RotateNTurns
    from floortrans.post_prosessing import get_polygons, split_prediction
    from scipy import stats

    # Upstream (2019) reads stats.mode(x).mode[0]; SciPy >= 1.11 returns scalars unless keepdims.
    post_prosessing.stats = SimpleNamespace(mode=lambda a: stats.mode(a, keepdims=True))

    h, w = rgb.shape[:2]
    ph, pw = -h % PAD, -w % PAD
    padded = np.pad(rgb, ((0, ph), (0, pw), (0, 0)), constant_values=255)
    device = next(model.parameters()).device
    image = (
        torch.from_numpy(padded).permute(2, 0, 1)[None].float().to(device) / 255 * 2 - 1
    )
    rot = RotateNTurns()
    preds = []
    with torch.no_grad():
        for forward, back in [
            (0, 0),
            (1, -1),
            (2, 2),
            (-1, 1),
        ]:  # as upstream samples.ipynb
            pred = model(rot(image, "tensor", forward))
            pred = rot(rot(pred, "tensor", back), "points", back)
            preds.append(pred[:, :, :h, :w].float().cpu())
    prediction = torch.cat(preds).mean(0, keepdim=True)
    heatmaps, rooms, icons = split_prediction(prediction, (h, w), SPLIT)
    room_map = rooms.argmax(
        0
    )  # before get_polygons, which zeroes the wall channels in place
    polygons, types, _, _ = get_polygons(
        (heatmaps, rooms, icons), threshold, [WINDOW, DOOR]
    )
    return polygons, types, room_map


def wall_thickness_px(rgb: np.ndarray, min_run: int = 4) -> float | None:
    """Most common run length of dark pixels along rows and columns: the drawn wall thickness.
    Runs shorter than `min_run` (text, dimension and hatch lines) are ignored."""
    dark = rgb.mean(axis=2) < 128
    runs = []
    for grid in (dark, dark.T):
        padded = np.pad(grid, ((0, 0), (1, 1))).astype(np.int8)
        edges = np.diff(padded, axis=1)
        starts, ends = np.nonzero(edges == 1), np.nonzero(edges == -1)
        runs.append(ends[1] - starts[1])
    runs = np.concatenate(runs)
    runs = runs[(runs >= min_run) & (runs < min(rgb.shape[:2]) // 4)]
    return float(np.bincount(runs).argmax()) if len(runs) else None


def normalise_scale(
    rgb: np.ndarray, target_px: float = 16.0
) -> tuple[np.ndarray, float]:
    """Resize so drawn walls are ~`target_px` thick, the scale CubiCasa5k reads best.
    Returns the image and its factor: original pixels per working pixel."""
    from PIL import Image

    thick = wall_thickness_px(rgb)
    # shortcut: assumes solid (filled) walls; plans that draw walls as hollow outlines have no thick
    # dark runs, so they keep their size (clamped), and need a manual metres_per_px check.
    factor = float(np.clip(thick / target_px, 0.25, 8.0)) if thick else 1.0
    if abs(factor - 1) < 0.15:
        return rgb, 1.0
    h, w = rgb.shape[:2]
    size = (max(round(w / factor), 1), max(round(h / factor), 1))
    return np.asarray(
        Image.fromarray(rgb).resize(size, Image.Resampling.LANCZOS)
    ), w / size[0]


def _centre_line(rect: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """4-corner rectangle -> (a, b, thickness): the long axis through its centre."""
    lo, hi = rect.min(0).astype(float), rect.max(0).astype(float)
    (w, h), c = hi - lo, (lo + hi) / 2
    if w >= h:
        return np.array([lo[0], c[1]]), np.array([hi[0], c[1]]), float(h)
    return np.array([c[0], lo[1]]), np.array([c[0], hi[1]]), float(w)


def to_scene(
    polygons, types, room_map: np.ndarray, metres_per_px: float = 0.01,
    wall_height: float = 2.6, min_wall_px: float = 4.0,
) -> Scene:  # fmt: skip
    m = metres_per_px
    walls: list[Wall] = []
    lines = []  # (wall, a_px, unit direction, length_px, thickness_px)
    for poly, t in zip(polygons, types, strict=True):
        if t["type"] == "wall" and t["class"] == WALL:
            a, b, thick = _centre_line(np.asarray(poly))
            length = float(np.linalg.norm(b - a))
            if length < min_wall_px:
                continue
            wall = Wall(id=f"wall-{len(walls) + 1}", a=tuple(a * m), b=tuple(b * m),
                        thickness=max(thick, 1.0) * m, height=wall_height)  # fmt: skip
            walls.append(wall)
            lines.append((wall, a, (b - a) / length, length, thick))

    openings: list[Opening] = []
    for poly, t in zip(polygons, types, strict=True):
        if t["type"] != "icon" or t["class"] not in (WINDOW, DOOR):
            continue
        rect = np.asarray(poly, dtype=float)
        centre = rect.mean(0)
        best = None
        for wall, a, d, length, thick in lines:
            along = float((centre - a) @ d)
            across = abs(float(np.cross(d, centre - a)))
            on_wall = -thick <= along <= length + thick and across <= max(thick, 4.0)
            if on_wall and (best is None or across < best[0]):
                best = (across, wall, a, d, length)
        if best is None:
            continue  # an opening not on any detected wall: leave it to the user
        _, wall, a, d, length = best
        proj = (rect - a) @ d
        start, end = max(float(proj.min()), 0.0), min(float(proj.max()), length)
        if end - start < 1.0:
            continue
        door = t["class"] == DOOR
        kind = "door" if door else "window"
        openings.append(Opening(
            id=f"{kind}-{sum(o.type == kind for o in openings) + 1}", wall_id=wall.id, type=kind,
            offset=start * m, width=(end - start) * m,
            height=min(2.1 if door else 1.2, wall_height), sill=0.0 if door else min(0.9, wall_height - 1.2),
        ))  # fmt: skip

    # Rooms are the faces enclosed by the wall centre lines (extended so junctions close), each
    # labelled by majority vote of the room class map. Upstream's room polygons are not used:
    # they come from a separate rectangle grid and need not line up with the walls.
    reach = max((t for *_, t in lines), default=0.0)
    segments = [
        LineString([a - d * reach, a + d * (length + reach)])
        for _, a, d, length, _ in lines
    ]
    rooms: list[Room] = []
    for face in polygonize(unary_union(segments)):
        face = face.simplify(1.0)
        if (
            not face.is_valid or face.area * m * m < 1.0
        ):  # under 1 m^2: a gap between walls
            continue
        rr, cc = draw.polygon(
            *np.asarray(face.exterior.coords).T[::-1], shape=room_map.shape
        )
        votes = np.bincount(room_map[rr, cc], minlength=len(ROOM_CLASSES))
        votes[[0, 1, WALL, RAILING]] = 0  # background, outdoor, walls: not a room type
        label = ROOM_CLASSES[int(votes.argmax())] if votes.any() else "Undefined"
        coords = [(x * m, y * m) for x, y in list(face.exterior.coords)[:-1]]
        rooms.append(Room(id=f"room-{len(rooms) + 1}", label=label, polygon=coords))
    return Scene(walls=walls, openings=openings, rooms=rooms)
