"""Light positions and colours, resolved once here for the 3D view, the plan and renders."""

import math

from scaenographia.design.anchors import room_pose, wall_pose
from scaenographia.scene.models import Light, LightKind, RoomAnchor, Scene
from scaenographia.scene.resolved import DerivedRoom, Issue, Pose, ResolvedLight
from scaenographia.styling.colour import rgb_to_hex

DEFAULT_CEILING = 2.6
FIXTURE_DEPTH = 0.06  # how far a wall light's centre sits off the wall face
PENDANT_DROP = 0.8  # below the ceiling
DEFAULT_HEIGHT: dict[LightKind, float] = {
    "wall": 1.8, "floor_lamp": 1.55, "table_lamp": 1.1, "strip": 1.45,  # strip: under wall cabinets
}  # fmt: skip


def kelvin_to_hex(k: float) -> str:
    """Black-body colour of `k` kelvin as sRGB (Tanner Helland's fit, good from 1000 to 40000 K)."""
    t = min(max(k, 1000.0), 40000.0) / 100
    r = 255.0 if t <= 66 else 329.698727446 * (t - 60) ** -0.1332047592
    g = (
        99.4708025861 * math.log(t) - 161.1195681661
        if t <= 66
        else 288.1221695283 * (t - 60) ** -0.0755148492
    )
    b = (
        255.0
        if t >= 66
        else 0.0
        if t <= 19
        else 138.5177312231 * math.log(t - 10) - 305.0447927307
    )
    return rgb_to_hex((r, g, b))


def ceiling_height(scene: Scene, room: DerivedRoom | None) -> float:
    walls = [
        w
        for w in scene.walls
        if room and w.id in room.wall_ids and w.kind != "boundary"
    ]
    return max((w.height for w in walls), default=DEFAULT_CEILING)


def resolve_lights(
    scene: Scene, rooms: list[DerivedRoom]
) -> tuple[dict[str, ResolvedLight], list[Issue]]:
    by_id = {r.id: r for r in rooms}
    out: dict[str, ResolvedLight] = {}
    issues: list[Issue] = []
    for light in scene.lights:
        a = light.anchor
        what = f"{light.kind.replace('_', ' ')} light"
        pose = (
            room_pose(what, light.id, a, by_id)
            if isinstance(a, RoomAnchor)
            else wall_pose(what, light.id, FIXTURE_DEPTH, a, scene)
        )
        if not isinstance(pose, Pose):
            issues.append(pose)
            continue
        ceiling = ceiling_height(scene, by_id.get(a.room_id))
        z = height(light, ceiling)
        if z > ceiling:
            issues.append(Issue(code="light_above_ceiling", message=f"{what} {light.id} is above the "
                                f"{ceiling:.2f} m ceiling", ids=[light.id], at=(pose.x, pose.y)))  # fmt: skip
            z = ceiling
        out[light.id] = ResolvedLight(
            kind=light.kind, room_id=a.room_id, x=pose.x, y=pose.y, z=z, yaw=pose.yaw,
            colour=kelvin_to_hex(light.colour_temp_k), lumens=light.lumens,
            beam_deg=light.beam_deg, length_m=light.length_m,
        )  # fmt: skip
    return out, issues


def height(light: Light, ceiling: float) -> float:
    if light.height_m is not None:
        return light.height_m
    if light.kind == "downlight":
        return ceiling
    if light.kind == "pendant":
        return ceiling - PENDANT_DROP
    return DEFAULT_HEIGHT[light.kind]
