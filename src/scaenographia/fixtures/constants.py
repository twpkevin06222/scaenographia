"""Built-in families: module kinds, standard widths and sizes, in metres. This is the one place to
change them. A family's run is laid out from its template (fixtures/builtins.py): fixed modules
in order, with fill slots between them that standard-width fill modules share; whatever no
standard width covers goes to fillers at the two ends.

Sizes follow common European fitted-furniture practice (60 cm kitchen carcasses, 90 cm worktop
height, 60 cm deep wardrobes); change them to your supplier's range.
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ModuleKind:
    widths: tuple[float, ...]  # standard widths, any order
    depth: float | None = None  # None: the family's
    height: float | None = None
    elevation: float = 0.0  # bottom above the floor (wall units)
    symbol: str = "plain"  # plan symbol, drawn by geometry/builtins.py


@dataclass(frozen=True)
class Fixed:
    kind: str
    optional: bool = False  # dropped, last first, when the run is too short
    grow: bool = False  # take the widest standard width up to FIXED_SHARE of the run
    width: float | None = (
        None  # a set width; None: the smallest standard one (or grown)
    )


@dataclass(frozen=True)
class Fill:
    kinds: tuple[str, ...]  # fill modules cycle through these
    min_m: float = 0.0  # at least this much fill here (a worktop between sink and hob)
    prefer: float = 0.6  # fill modules come as close to this width as the length allows


@dataclass(frozen=True)
class Family:
    depth: float
    height: float
    modules: dict[str, ModuleKind]
    template: tuple[Fixed | Fill, ...]
    min_length: float
    upper: str | None = None  # kitchens: this kind over every base-height module...
    upper_over: dict[str, str] = field(
        default_factory=dict
    )  # ...or this one over these kinds


FIXED_SHARE = (
    0.35  # a fixed module (a hob, a media unit) takes at most this share of the run
)
WORKTOP_HEIGHT = 0.9
WALL_UNIT_ELEVATION = (
    1.45  # underside of kitchen wall units: 55 cm above a 90 cm worktop
)
STEP = 0.05  # widths are multiples of this

FAMILIES: dict[str, Family] = {
    "kitchen": Family(
        depth=0.6,
        height=WORKTOP_HEIGHT,
        modules={
            "base": ModuleKind(
                (0.3, 0.4, 0.45, 0.5, 0.6, 0.8, 0.9, 1.0), symbol="worktop"
            ),
            "drawers": ModuleKind((0.4, 0.5, 0.6, 0.8, 0.9), symbol="drawers"),
            "sink": ModuleKind((0.6, 0.8, 0.9), symbol="sink"),
            "dishwasher": ModuleKind((0.45, 0.6), symbol="appliance"),
            "hob": ModuleKind((0.6, 0.8, 0.9), symbol="hob"),
            "tall_fridge": ModuleKind((0.6,), height=2.15, symbol="tall"),
            "tall_oven": ModuleKind((0.6,), height=2.15, symbol="tall"),
            "wall_unit": ModuleKind(
                (0.3, 0.4, 0.45, 0.5, 0.6, 0.8, 0.9, 1.0),
                depth=0.35,
                height=0.72,
                elevation=WALL_UNIT_ELEVATION,
                symbol="upper",
            ),
            "hood": ModuleKind(
                (0.6, 0.8, 0.9), depth=0.4, height=0.45, elevation=1.6, symbol="upper"
            ),
        },
        template=(
            Fixed("tall_fridge", optional=True),
            Fill(("drawers", "base")),
            Fixed("sink"),
            Fixed("dishwasher", optional=True, width=0.6),
            Fill(("base", "drawers"), min_m=0.6),  # landing space between sink and hob
            Fixed("hob"),
            Fill(("drawers", "base")),
        ),
        min_length=1.8,
        upper="wall_unit",
        upper_over={"hob": "hood"},
    ),
    "wardrobe": Family(
        depth=0.6,
        height=2.3,
        modules={
            "hanging": ModuleKind((0.5, 0.6, 0.75, 0.8, 1.0), symbol="hanging"),
            "shelves": ModuleKind((0.4, 0.5, 0.6, 0.8), symbol="shelves"),
            "drawers": ModuleKind((0.4, 0.5, 0.6, 0.8), symbol="drawers"),
        },
        template=(Fill(("hanging", "shelves", "hanging", "drawers"), prefer=0.8),),
        min_length=0.5,
    ),
    "vanity": Family(
        depth=0.5,
        height=0.85,
        modules={
            "basin": ModuleKind((0.5, 0.6, 0.8), symbol="basin"),
            "drawers": ModuleKind((0.3, 0.4, 0.5, 0.6), symbol="drawers"),
            "tall": ModuleKind((0.3, 0.4), depth=0.35, height=1.8, symbol="tall"),
        },
        template=(
            Fixed("tall", optional=True),
            Fill(("drawers",), prefer=0.4),
            Fixed("basin"),
            Fill(("drawers",), prefer=0.4),
        ),
        min_length=0.5,
    ),
    "shelving": Family(
        depth=0.35,
        height=2.2,
        modules={
            "open": ModuleKind((0.4, 0.5, 0.6, 0.8, 0.9, 1.0), symbol="shelves"),
            "closed": ModuleKind((0.4, 0.5, 0.6, 0.8), symbol="doors"),
        },
        template=(Fill(("open", "open", "closed"), prefer=0.8),),
        min_length=0.4,
    ),
    "tv_unit": Family(
        depth=0.45,
        height=0.5,
        modules={
            "media": ModuleKind((1.2, 1.5, 1.8), symbol="media"),
            "drawers": ModuleKind((0.4, 0.5, 0.6), symbol="drawers"),
            "open": ModuleKind((0.4, 0.5, 0.6), symbol="shelves"),
            "tall_shelf": ModuleKind((0.4, 0.5), depth=0.35, height=1.9, symbol="tall"),
        },
        template=(
            Fixed("tall_shelf", optional=True),
            Fill(("drawers", "open"), prefer=0.5),
            Fixed("media", grow=True),
            Fill(("drawers", "open"), prefer=0.5),
            Fixed("tall_shelf", optional=True),
        ),
        min_length=1.2,
    ),
    "window_seat": Family(
        depth=0.5,
        height=0.45,
        modules={
            "seat": ModuleKind((0.6, 0.8, 0.9, 1.0, 1.2), symbol="seat"),
            "drawers": ModuleKind((0.4, 0.5, 0.6), symbol="drawers"),
        },
        template=(
            Fixed("drawers", optional=True),
            Fill(("seat",), prefer=1.0),
            Fixed("drawers", optional=True),
        ),
        min_length=0.6,
    ),
}
