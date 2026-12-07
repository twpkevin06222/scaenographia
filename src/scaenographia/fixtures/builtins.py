"""Lay out a built-in run: its family's template filled to the exact length with standard-width
modules, deterministically. Fixed modules (sink, hob, media unit) keep their order; fill modules
share the rest; what no standard width covers becomes a filler panel at each end."""

from scaenographia.fixtures.constants import (
    FAMILIES,
    FIXED_SHARE,
    STEP,
    Family,
    Fill,
    Fixed,
)
from scaenographia.scene.models import BuiltInModule

FILLER = "filler"


class LayoutError(ValueError):
    """The run cannot hold the family's required modules; the message says why."""


def _units(m: float) -> int:
    return round(m / STEP)


def fill_widths(total: float, widths: set[float], prefer: float = 0.6) -> list[float]:
    """Standard widths covering as much of `total` as possible, each as close to `prefer` as it
    can be (fewer odd sizes); widest first."""
    n, ws = int(total / STEP + 1e-6), sorted({_units(w) for w in widths})
    p = prefer / STEP
    best: list[float | None] = [0.0] + [
        None
    ] * n  # least cost summing to exactly i units
    back = [0] * (n + 1)
    for i in range(1, n + 1):
        for w in ws:
            prev = best[i - w] if w <= i else None
            cost = None if prev is None else prev + 0.2 + 4 * ((w - p) / p) ** 2
            if cost is not None and (best[i] is None or cost < best[i] - 1e-12):  # type: ignore[operator]
                best[i], back[i] = cost, w
    i = max(j for j in range(n + 1) if best[j] is not None)
    out = []
    while i:
        out.append(back[i])
        i -= back[i]
    return sorted((round(u * STEP, 3) for u in out), reverse=True)


def _fixed_width(f: Family, slot: Fixed, length: float, room: float) -> float:
    if slot.width is not None:
        return slot.width
    widths = sorted(f.modules[slot.kind].widths)
    if not slot.grow:
        return widths[0]
    fits = [
        w for w in widths if w <= max(widths[0], length * FIXED_SHARE) and w <= room
    ]
    return fits[-1] if fits else widths[0]


def layout(family: str, length: float) -> list[BuiltInModule]:
    f = FAMILIES[family]
    if length + 1e-9 < f.min_length:
        raise LayoutError(f"a {family.replace('_', ' ')} needs at least {f.min_length:g} m of wall; "
                          f"this run is {length:.2f} m")  # fmt: skip
    slots = list(f.template)

    def minimum(ss: list[Fixed | Fill]) -> float:
        return sum(
            min(f.modules[s.kind].widths) if isinstance(s, Fixed) else s.min_m
            for s in ss
        )

    while minimum(slots) > length + 1e-9:  # drop optional fixed modules, last first
        optional = [
            i for i, s in enumerate(slots) if isinstance(s, Fixed) and s.optional
        ]
        if not optional:
            raise LayoutError(f"{length:.2f} m is too short for a {family.replace('_', ' ')} with "
                              f"{', '.join(s.kind for s in slots if isinstance(s, Fixed))}")  # fmt: skip
        slots.pop(optional[-1])
    # fixed widths, leaving the fill minimums their room
    room = length - minimum(slots)
    widths: dict[int, float] = {}
    for i, s in enumerate(slots):
        if isinstance(s, Fixed):
            w0 = min(f.modules[s.kind].widths)
            widths[i] = _fixed_width(f, s, length, room + w0)
            room -= widths[i] - w0
    fills = [i for i, s in enumerate(slots) if isinstance(s, Fill)]
    rest = length - sum(widths.values())
    kinds = {k for i in fills for k in slots[i].kinds}  # type: ignore[union-attr]
    prefer = sum(slots[i].prefer for i in fills) / len(fills) if fills else 0.6  # type: ignore[union-attr]
    pool = (
        fill_widths(rest, {w for k in kinds for w in f.modules[k].widths}, prefer)
        if fills
        else []
    )
    per_slot: dict[int, list[float]] = {i: [] for i in fills}
    for i in fills:  # minimums first, widest modules first
        s = slots[i]
        assert isinstance(s, Fill)
        while sum(per_slot[i]) + 1e-9 < s.min_m and pool:
            per_slot[i].append(pool.pop(0))
    order = sorted(fills, key=lambda i: (len(per_slot[i]) > 0, i))
    for n, w in enumerate(
        pool
    ):  # then round robin, so a centred fixed module stays centred
        per_slot[order[n % len(order)]].append(w)
    for i in fills:
        s = slots[i]
        assert isinstance(s, Fill)
        if sum(per_slot[i]) + 1e-9 < s.min_m:
            raise LayoutError(f"{length:.2f} m leaves no room for {s.min_m:g} m of "
                              f"{'/'.join(s.kinds)} beside the fixed modules")  # fmt: skip

    modules: list[BuiltInModule] = []
    for i, s in enumerate(slots):
        if isinstance(s, Fixed):
            modules.append(BuiltInModule(kind=s.kind, width=widths[i]))
            continue
        for n, w in enumerate(sorted(per_slot[i], reverse=True)):
            cycle = s.kinds[n % len(s.kinds) :] + s.kinds[: n % len(s.kinds)]
            kind = next(
                (
                    k
                    for k in cycle
                    if any(abs(w - x) < 1e-6 for x in f.modules[k].widths)
                ),
                cycle[0],
            )
            modules.append(BuiltInModule(kind=kind, width=w))
    gap = round(length - sum(m.width for m in modules), 6)
    if gap > 1e-6:  # fillers at both ends, so the run is symmetric
        half = round(gap / 2, 6)
        modules = [BuiltInModule(kind=FILLER, width=half), *modules,
                   BuiltInModule(kind=FILLER, width=round(gap - half, 6))]  # fmt: skip
    return modules


def check(family: str, length: float, modules: list[BuiltInModule]) -> str | None:
    """Why these modules do not make this run, or None."""
    f = FAMILIES[family]
    bad = [m.kind for m in modules if m.kind != FILLER and m.kind not in f.modules]
    if bad:
        return f"a {family} has no {', '.join(sorted(set(bad)))} modules"
    total = sum(m.width for m in modules)
    if abs(total - length) > 1e-3:
        return f"the modules add up to {total:.3f} m, not the run's {length:.3f} m"
    return None
