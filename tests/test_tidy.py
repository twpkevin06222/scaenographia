"""Tidying a drafted plan: small wall gaps close, stray pieces go, openings stay put."""

import math

import pytest
from fastapi.testclient import TestClient
from pydantic import TypeAdapter
from shapely import Point

from scaenographia.api.main import app
from scaenographia.design.ops import AddWall, Op, OpError, TidyWalls
from scaenographia.design.tidy import tidy
from scaenographia.design.variants import replay, resolve
from scaenographia.scene.models import Opening, Room, Scene, Wall
from scaenographia.styling.light_prompting import not_in_room

T = 0.1  # wall thickness


def wall(i: str, a, b, kind="exterior", t=T) -> Wall:
    return Wall(id=i, a=a, b=b, thickness=t, height=2.6, kind=kind)


def drafted() -> Scene:
    """A 4 x 3 m room as a vectorizer drafts it: every corner a little off."""
    return Scene(
        walls=[
            wall("bottom", (0.08, 0), (4, 0)),  # stops 8 cm short of the left wall
            wall("right", (4, 0), (4, 1.4)),
            wall("right2", (4, 1.52), (4, 3)),  # a 12 cm gap in a straight wall
            wall("top", (4.06, 3), (0, 3)),  # overshoots the right wall by 6 cm
            wall("left", (0, 2.9), (0, 0)),  # stops 10 cm short of the top wall
            wall("stub", (2, 3), (2, 3.04)),  # a 4 cm dangling stub
            wall(
                "twin", (1.0, 0.03), (1.6, 0.03), t=0.05
            ),  # a duplicate inside the bottom wall
            wall(
                "half", (2, 1.5), (3, 1.5), kind="partition"
            ),  # free-standing on purpose
            wall(
                "near", (0.35, 1.0), (1.0, 1.0), kind="partition"
            ),  # 35 cm from the left wall
        ],
        openings=[
            Opening(
                id="door",
                wall_id="bottom",
                type="door",
                offset=1.0,
                width=0.8,
                height=2.0,
            ),
            Opening(
                id="win",
                wall_id="left",
                type="window",
                offset=0.5,
                width=1.0,
                height=1.2,
                sill=0.9,
            ),
        ],
        rooms=[Room(id="living", label="Living", type="living", seed=(1.0, 2.0))],
    )


def centre(s: Scene, opening_id: str) -> tuple[float, float]:
    o = next(o for o in s.openings if o.id == opening_id)
    w = next(w for w in s.walls if w.id == o.wall_id)
    t = (o.offset + o.width / 2) / w.length
    return (w.a[0] + (w.b[0] - w.a[0]) * t, w.a[1] + (w.b[1] - w.a[1]) * t)


def test_tidy_closes_the_room_in_one_undoable_op():
    base = drafted()
    assert resolve(base, []).rooms[0].polygon is None
    t = tidy(base)
    assert t.op is not None
    after = resolve(base, [t.op])
    assert after.rooms[0].area == pytest.approx(12.0, abs=1e-6)
    assert {"stub", "twin"} <= set(t.op.removed) and "half" not in t.op.removed
    s = replay(base, [t.op])
    for i in ("door", "win"):  # openings keep their place in the plan
        assert math.dist(centre(base, i), centre(s, i)) < 1e-9
    assert not any(
        w.code == "structural_wall_edited" for w in after.warnings
    )  # a drawing fix
    assert tidy(s).op is None  # nothing left to do
    assert replay(base, []) == base  # dropping the op (undo) restores the draft


def square(top: list[Wall]) -> Scene:
    """A closed 4 x 3 m room whose top wall is the given pieces."""
    return Scene(
        walls=[
            wall("bottom", (0, 0), (4, 0)),
            wall("right", (4, 0), (4, 3)),
            *top,
            wall("left", (0, 3), (0, 0)),
        ],
        rooms=[Room(id="living", label="Living", type="living", seed=(2, 1.5))],
    )


def test_pieces_of_one_wall_merge_though_their_thickness_was_misread():
    t = tidy(
        square(
            [
                wall("top", (4, 3), (1.5, 3), t=0.2),
                wall("bit", (1.5, 3), (0, 3), t=0.08),
            ]
        )
    )
    assert t.op is not None and t.op.removed == ["bit"]
    [top] = [w for w in t.op.walls if w.id == "top"]
    assert (top.a, top.b, top.thickness) == ((4, 3), (0, 3), 0.2)  # the longer piece's


def test_a_duplicate_joined_at_both_ends_goes():
    base = square([wall("top", (4, 3), (0, 3)), wall("dup", (4, 3), (3.8, 3), t=0.05)])
    t = tidy(base)
    assert t.op is not None and t.op.removed == ["dup"]
    assert resolve(base, [t.op]).rooms[0].area == pytest.approx(12.0, abs=1e-6)


def test_tidying_a_wall_drawn_after_the_draft_still_resolves():
    base = square([wall("top", (4, 3), (0, 3))])
    drawn = AddWall(
        wall=wall("new", (2, 0.05), (2, 1.5), kind="partition")
    )  # 5 cm short
    t = tidy(replay(base, [drawn]))
    assert t.op is not None and [w.id for w in t.op.walls] == ["new"]
    assert resolve(base, [drawn, t.op]).scene.walls[-1].a == (2, 0)


def test_near_misses_are_reported_and_meant_free_ends_are_not():
    t = tidy(drafted())
    assert [(u.wall_id, round(u.gap, 2)) for u in t.unresolved] == [("near", 0.35)]


def test_op_round_trips_and_refuses_to_drop_a_wall_with_openings():
    op = tidy(drafted()).op
    assert TypeAdapter(Op).validate_json(op.model_dump_json()) == op
    with pytest.raises(OpError, match="has openings"):
        TidyWalls(walls=[], removed=["bottom"]).apply(drafted())


def test_region_outside_any_room_says_why():
    open_room = resolve(drafted(), [])
    assert "closed by walls" in str(not_in_room(open_room, Point(1, 2)))
    unlabelled = drafted().model_copy(update={"rooms": []})
    closed = resolve(unlabelled, [tidy(unlabelled).op])
    assert "no room label" in str(not_in_room(closed, Point(1, 2)))


def test_tidy_walls_endpoint(tmp_path, monkeypatch):
    monkeypatch.setenv("SCAENOGRAPHIA_DATA", str(tmp_path))
    c = TestClient(app)
    pid = c.post("/projects", json={"name": "draft"}).json()["id"]
    c.post(f"/projects/{pid}/bases", json=drafted().model_dump(mode="json"))
    vid = c.post(f"/projects/{pid}/variants", json={"name": "A"}).json()["id"]
    url = f"/projects/{pid}/variants/{vid}"
    body = c.post(f"{url}/tidy-walls").json()
    assert c.get(url).json()["ops"] == []  # proposed, not applied
    r = c.post(f"{url}/ops", json=[body["op"]])
    assert r.status_code == 200 and r.json()["rooms"][0]["polygon"] is not None
    assert c.post(f"{url}/tidy-walls").json()["op"] is None
