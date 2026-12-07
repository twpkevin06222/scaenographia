"""The local VLM reads an object cutout (plus the full reference image, for context and any
printed dimensions) into category, style, materials, colours and size."""

import re
from pathlib import Path
from typing import Annotated, Any

from pydantic import BaseModel, Field

from scaenographia.prompting.client import extract_json, user_message


class ReadDimensions(BaseModel):
    width_cm: float | None = Field(default=None, description="Across the front.")
    depth_cm: float | None = Field(default=None, description="Front to back.")
    height_cm: float | None = None
    source_text: str | None = Field(
        default=None,
        description="The text the sizes were read from, verbatim, e.g. '140 x 78 cm'.",
    )


class ObjectReading(BaseModel):
    category: str = Field(
        description="One of the listed categories, or the closest one."
    )
    style_tags: list[str] = Field(
        description="2-5 short style words, e.g. 'mid-century', 'oak'."
    )
    materials: list[str]
    colours: list[str]
    dimensions: ReadDimensions | None = Field(
        default=None,
        description="Only sizes printed or written in the image (a product page, a label). "
        "Never estimated from how it looks.",
    )
    confidence: Annotated[
        float, Field(ge=0, le=1, description="How sure the category is.")
    ]

    def dims_m(self) -> tuple[float, float, float] | None:
        """(width, depth, height) in metres when all three were read."""
        d = self.dimensions
        if d is None or None in (d.width_cm, d.depth_cm, d.height_cm):
            return None
        return (d.width_cm / 100, d.depth_cm / 100, d.height_cm / 100)  # type: ignore[operator]


def _quoted(d: ReadDimensions) -> bool:
    """Every size it gave (cm) appears in the text it says it read them from, in cm, mm or m."""
    text = (d.source_text or "").replace(",", ".")
    found = [float(n) for n in re.findall(r"\d+(?:\.\d+)?", text)]
    sizes = [v for v in (d.width_cm, d.depth_cm, d.height_cm) if v is not None]
    return bool(sizes) and all(
        any(abs(n * k - v) < 0.6 for n in found for k in (1, 0.1, 100)) for v in sizes
    )


PROMPT = """The first image is one object cut out of the second image. Describe that object for a
furniture catalogue. Categories: {categories}.
If the second image prints its dimensions (a product page, a spec table), copy them; otherwise
leave dimensions empty. Do not guess sizes from appearance."""


def read_object(
    cutout: Path, image: Path, categories: list[str], client: Any = None
) -> ObjectReading:
    reading = extract_json(
        [
            user_message(
                PROMPT.format(categories=", ".join(categories)), [cutout, image]
            )
        ],
        ObjectReading,
        client,
    )
    if reading.dimensions and not _quoted(reading.dimensions):
        reading.dimensions = (
            None  # a guess from appearance, not text read off the image
        )
    reading.style_tags = reading.style_tags[:5]
    if reading.category not in categories:
        # keep what it said but flag it: no size prior and no catalogue match will exist for it
        reading.confidence = min(reading.confidence, 0.3)
    return reading
