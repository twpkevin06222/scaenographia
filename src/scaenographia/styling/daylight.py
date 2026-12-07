"""The sun from the site, the date and the time (NOAA's solar position equations, good to about
a degree from 1900 to 2100), turned into a direction in plan coordinates using north_deg."""

import math
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from pydantic import Field

from scaenographia.scene.models import Model, Site

DEFAULT_SITE = Site(
    latitude=48.2, longitude=16.37, timezone="Europe/Vienna"
)  # until one is set
STEP_MIN = 10
GOLDEN_ELEVATION = 6.0  # degrees: "golden hour" is when the afternoon sun sinks to this
MORNING = time(9, 0)


class SunSample(Model):
    minute: int = Field(description="Local minutes after midnight.")
    azimuth: float = Field(description="Degrees clockwise from north.")
    elevation: float = Field(description="Degrees above the horizon; below 0 is night.")
    direction: tuple[float, float, float] = Field(
        description="Unit vector towards the sun: plan x, plan y, up."
    )


class Daylight(Model):
    site: Site
    date: date
    path: list[SunSample] = Field(description=f"Every {STEP_MIN} minutes of the day.")
    presets: dict[str, int | None] = Field(
        description="Preset -> local minute; evening is None: artificial light only."
    )


def solar_position(site: Site, when: datetime) -> tuple[float, float]:
    """(azimuth clockwise from north, elevation), degrees, for a timezone-aware time."""
    utc = when.astimezone(ZoneInfo("UTC"))
    jd = utc.timestamp() / 86400 + 2440587.5
    t = (jd - 2451545) / 36525
    l0 = (280.46646 + t * (36000.76983 + t * 0.0003032)) % 360
    m = math.radians(357.52911 + t * (35999.05029 - 0.0001537 * t))
    e = 0.016708634 - t * (0.000042037 + 0.0000001267 * t)
    c = (math.sin(m) * (1.914602 - t * (0.004817 + 0.000014 * t))
         + math.sin(2 * m) * (0.019993 - 0.000101 * t) + math.sin(3 * m) * 0.000289)  # fmt: skip
    omega = math.radians(125.04 - 1934.136 * t)
    lam = math.radians(l0 + c - 0.00569 - 0.00478 * math.sin(omega))
    eps0 = 23 + (26 + (21.448 - t * (46.815 + t * (0.00059 - t * 0.001813))) / 60) / 60
    eps = math.radians(eps0 + 0.00256 * math.cos(omega))
    decl = math.asin(math.sin(eps) * math.sin(lam))
    y = math.tan(eps / 2) ** 2
    l0r = math.radians(l0)
    eq_time = 4 * math.degrees(
        y * math.sin(2 * l0r) - 2 * e * math.sin(m) + 4 * e * y * math.sin(m) * math.cos(2 * l0r)
        - 0.5 * y * y * math.sin(4 * l0r) - 1.25 * e * e * math.sin(2 * m)
    )  # fmt: skip
    minutes = utc.hour * 60 + utc.minute + utc.second / 60
    hour_angle = math.radians((minutes + eq_time + 4 * site.longitude) / 4 - 180)
    lat = math.radians(site.latitude)
    cos_zenith = math.sin(lat) * math.sin(decl) + math.cos(lat) * math.cos(
        decl
    ) * math.cos(hour_angle)
    elevation = 90 - math.degrees(math.acos(max(-1.0, min(1.0, cos_zenith))))
    azimuth = math.degrees(math.atan2(
        math.sin(hour_angle), math.cos(hour_angle) * math.sin(lat) - math.tan(decl) * math.cos(lat)
    )) + 180  # fmt: skip
    return azimuth % 360, elevation


def sun_direction(
    azimuth: float, elevation: float, north_deg: float
) -> tuple[float, float, float]:
    """Towards the sun in plan coordinates (x right, y down the page, z up). North is plan up
    (-y) turned clockwise on the page by north_deg; azimuth turns clockwise from north."""
    n, a, el = (math.radians(v) for v in (north_deg, azimuth, elevation))
    north = (math.sin(n), -math.cos(n))
    east = (math.cos(n), math.sin(n))
    h = math.cos(el)
    x = h * (math.cos(a) * north[0] + math.sin(a) * east[0])
    y = h * (math.cos(a) * north[1] + math.sin(a) * east[1])
    return round(x, 6), round(y, 6), round(math.sin(el), 6)


def daylight(site: Site | None, day: date, north_deg: float) -> Daylight:
    site = site or DEFAULT_SITE
    tz = ZoneInfo(site.timezone)
    path = []
    for minute in range(0, 24 * 60, STEP_MIN):
        when = datetime.combine(day, time()) + timedelta(minutes=minute)
        az, el = solar_position(site, when.replace(tzinfo=tz))
        path.append(SunSample(minute=minute, azimuth=round(az, 3), elevation=round(el, 3),
                              direction=sun_direction(az, el, north_deg)))  # fmt: skip
    noon = max(path, key=lambda s: s.elevation)
    golden = next(
        (s for s in path if s.minute > noon.minute and s.elevation <= GOLDEN_ELEVATION),
        None,
    )
    up = [s for s in path if s.elevation > 0]
    morning = (
        MORNING.hour * 60
        if up and up[0].minute < MORNING.hour * 60
        else (up[0].minute + 60 if up else None)
    )
    presets: dict[str, int | None] = {
        "morning": morning if up else None,
        "midday": noon.minute if noon.elevation > 0 else None,
        "golden_hour": golden.minute
        if golden and noon.elevation > GOLDEN_ELEVATION
        else None,
        "evening": None,
    }
    return Daylight(site=site, date=day, path=path, presets=presets)
