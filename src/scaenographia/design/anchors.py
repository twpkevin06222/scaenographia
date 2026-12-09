"""Object poses from anchors, recomputed on every resolve so objects follow wall edits.

An anchor that no longer resolves (its wall or room is gone, its offset is off the wall) is
flagged; the object stays in the scene, without a pose, for the user to fix.
"""

import math

from shapely import Polygon

from scaenographia.scene.models import (
    Annotation,
    Dims,
    Point2,
    RoomAnchor,
    Scene,
    SceneObject,
    WallAnchor,
)
from scaenographia.scene.resolved import DerivedRoom, Issue, Pose


def footprint(pose: Pose, dims: Dims) -> Polygon:
    c, s = math.cos(math.radians(pose.yaw)), math.sin(math.radians(pose.yaw))
    corners = [
        (-dims.w / 2, -dims.d / 2),
        (dims.w / 2, -dims.d / 2),
        (dims.w / 2, dims.d / 2),
    ]
    corners.append((-dims.w / 2, dims.d / 2))
    return Polygon(
        [(pose.x + x * c - y * s, pose.y + x * s + y * c) for x, y in corners]
    )


def _wall_pose(obj: SceneObject, anchor: WallAnchor, scene: Scene) -> Pose | Issue:
    return wall_pose(obj.category, obj.id, obj.dims.d, anchor, scene)


def wall_pose(
    what: str, item_id: str, depth: float, anchor: WallAnchor, scene: Scene
) -> Pose | Issue:
    """The pose of something `depth` deep anchored to a wall (an object, a light)."""
    wall = next((w for w in scene.walls if w.id == anchor.wall_id), None)
    if wall is None:
        return Issue(
            code="anchor_wall_missing",
            message=f"{what} {item_id} was anchored to wall {anchor.wall_id}, now gone",
            ids=[item_id, anchor.wall_id],
            at=None,
        )
    (ax, ay), (bx, by) = wall.a, wall.b
    ux, uy = (bx - ax) / wall.length, (by - ay) / wall.length
    nx, ny = (-uy, ux) if anchor.side == "left" else (uy, -ux)
    out = wall.thickness / 2 + anchor.distance_from_wall_m + depth / 2
    x = ax + ux * anchor.offset_m + nx * out
    y = ay + uy * anchor.offset_m + ny * out
    if not 0 <= anchor.offset_m <= wall.length:
        return Issue(
            code="anchor_off_wall",
            message=f"{what} {item_id} sits past the end of wall {wall.id}",
            ids=[item_id, wall.id],
            at=(x, y),
        )
    yaw = math.degrees(math.atan2(ny, nx)) - 90 + anchor.yaw_rel
    return Pose(x=x, y=y, yaw=yaw % 360)


def _room_pose(
    obj: SceneObject, anchor: RoomAnchor, rooms: dict[str, DerivedRoom]
) -> Pose | Issue:
    return room_pose(obj.category, obj.id, anchor, rooms)


def room_pose(
    what: str, item_id: str, anchor: RoomAnchor, rooms: dict[str, DerivedRoom]
) -> Pose | Issue:
    room = rooms.get(anchor.room_id)
    if room is None or room.polygon is None:
        return Issue(
            code="anchor_room_missing",
            message=f"{what} {item_id} was placed in room {anchor.room_id}, which has no outline",
            ids=[item_id, anchor.room_id],
            at=None,
        )
    xs = [p[0] for p in room.polygon.exterior]
    ys = [p[1] for p in room.polygon.exterior]
    x = min(xs) + anchor.u * (max(xs) - min(xs))
    y = min(ys) + anchor.v * (max(ys) - min(ys))
    return Pose(x=x, y=y, yaw=anchor.yaw % 360)


def room_anchor(room: DerivedRoom, x: float, y: float, yaw: float = 0.0) -> RoomAnchor:
    """The anchor that room_pose turns back into (x, y, yaw): fractions of the room's box."""
    xs = [p[0] for p in room.polygon.exterior] if room.polygon else [x]
    ys = [p[1] for p in room.polygon.exterior] if room.polygon else [y]
    w, h = max(xs) - min(xs) or 1.0, max(ys) - min(ys) or 1.0
    return RoomAnchor(
        room_id=room.id,
        u=round((x - min(xs)) / w, 7),
        v=round((y - min(ys)) / h, 7),
        yaw=round(yaw % 360, 4),
    )


def annotation_at(a: Annotation, poses: dict[str, Pose]) -> Point2:
    """Where a comment's pin goes: on its object while that is placed, else its own position."""
    p = poses.get(a.object_id) if a.object_id else None
    return (p.x, p.y) if p else a.position


def resolve_poses(
    scene: Scene, rooms: list[DerivedRoom]
) -> tuple[dict[str, Pose], list[Issue]]:
    by_id = {r.id: r for r in rooms}
    poses: dict[str, Pose] = {}
    issues: list[Issue] = []
    for obj in scene.objects:
        a = obj.anchor
        got = (
            _wall_pose(obj, a, scene)
            if isinstance(a, WallAnchor)
            else _room_pose(obj, a, by_id)
        )
        if isinstance(got, Pose):
            poses[obj.id] = got
        else:
            issues.append(got)
        if isinstance(a, WallAnchor) and a.room_id not in by_id:
            issues.append(
                Issue(
                    code="anchor_room_missing",
                    message=f"{obj.category} {obj.id} belongs to room {a.room_id}, now gone",
                    ids=[obj.id, a.room_id],
                    at=None,
                )
            )
    return poses, issues
