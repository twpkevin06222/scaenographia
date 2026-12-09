"""The diffusion prompt, built deterministically: the same room, style, lighting and extra text
always give the same prompt, whatever order the scene lists things in. No LLM is involved."""

from collections import Counter

from scaenographia.scene.models import ROLES, RoomType
from scaenographia.scene.resolved import ResolvedScene
from scaenographia.styling.library import styles_for

ROOM_WORDS: dict[RoomType, str] = {
    "living": "living room", "dining": "dining room", "kitchen": "kitchen",
    "bedroom": "bedroom", "bathroom": "bathroom", "toilet": "toilet", "study": "study",
    "entry": "entrance hall", "corridor": "hallway", "laundry": "laundry room",
    "balcony": "balcony", "storage": "storage room", "other": "room",
}  # fmt: skip
LIGHTING: dict[str, str] = {
    "morning": "soft cool morning daylight through the windows",
    "midday": "bright, even midday daylight",
    "golden_hour": "warm low golden-hour sunlight with long soft shadows",
    "evening": "evening, no daylight, lit warmly by the room's own lamps",
}
DEFAULT_LIGHTING = "natural daylight through the windows"
NEGATIVE = (
    "blurry, low quality, distorted perspective, warped or curved walls, extra doors, extra "
    "windows, moved furniture, people, text, watermark, cartoon, illustration"
)
KEEP = (
    "Keep the exact camera, room geometry, walls, windows, doors and every piece of furniture "
    "where it is"
)


def _count(n: int, thing: str) -> str:
    """'sofa', '2 dining chairs', '12 downlights'."""
    return f"{n} {thing}s" if n > 1 else thing


def build_prompt(
    r: ResolvedScene, room_id: str | None, lighting: str | None, extra: str = ""
) -> str:
    """Room type, its resolved style (style words and the materials per role), its furniture,
    the lighting preset and the user's extra text, in a fixed order."""
    room = next((x for x in r.rooms if x.id == room_id), None)
    kind = ROOM_WORDS[room.type] if room else "interior"
    parts = [f"Photorealistic interior design photograph of a {kind}"]

    seed_room = next((x for x in r.scene.rooms if x.id == room_id), None)
    style_id = (seed_room.style_id if seed_room else None) or r.scene.house_style
    style = styles_for(r.scene).get(style_id) if style_id else None
    if style:
        words = [f"{style.name} style"]
        if style.spec:
            words += sorted(style.spec.mood) + sorted(style.spec.furniture)
        parts.append(", ".join(words))

    by_role: dict[str, set[str]] = {}
    for s in r.surfaces.values():
        if s.room_id == room_id and s.role and s.material_id in r.materials:
            by_role.setdefault(s.role, set()).add(r.materials[s.material_id].name)
    finishes = [
        f"{role.replace('_', ' ')}: {' and '.join(sorted(by_role[role]))}"
        for role in ROLES
        if role in by_role
    ]
    if finishes:
        parts.append("; ".join(finishes))

    things = Counter(
        o.category.replace("_", " ")
        for o in r.scene.objects
        if o.anchor.room_id == room_id and o.id in r.poses
    )
    if things:
        parts.append(
            "Furniture: " + ", ".join(_count(n, c) for c, n in sorted(things.items()))
        )

    parts.append(f"Lighting: {LIGHTING.get(lighting or '', DEFAULT_LIGHTING)}")
    lamps = Counter(
        lt.kind.replace("_", " ") for lt in r.lights.values() if lt.room_id == room_id
    )
    if lamps and lighting == "evening":
        parts.append(
            "Lamps: " + ", ".join(_count(n, k) for k, n in sorted(lamps.items()))
        )
    if style and style.spec and style.spec.lighting:
        parts.append(", ".join(sorted(style.spec.lighting)))
    if extra.strip():
        parts.append(" ".join(extra.split()))
    parts.append(KEEP)
    return ". ".join(parts) + "."


def for_backend(prompt: str, backend: str, control: str, reference: bool) -> str:
    """Says which input image is which, for backends that take images with the prompt."""
    if backend == "qwen_edit":
        roles = [
            "Picture 1 is a plain 3D view of the room",
            f"picture 2 is its {'depth map (near is white)' if control == 'depth' else 'edge map'}",
        ]
        if reference:
            roles.append(
                "picture 3 is a style reference: match its materials, colours and mood"
            )
        return "; ".join(roles) + ". Turn picture 1 into this: " + prompt
    if backend == "flux2_klein4b":
        extra = " The second image is a style reference." if reference else ""
        return f"Turn the first image, a plain 3D view, into this:{extra} {prompt}"
    return prompt
