"""Reading whole-slide images: pyramid levels, physical resolution and downsampled overviews.

A whole-slide image (WSI) is stored as a resolution pyramid: level 0 is the full scan
(~0.25 um/px, "40x"), and every further level is a downsampled copy of it. All
coordinates passed to ``read_region`` are level-0 pixels, whichever level is read.

The functions here accept any object shaped like ``openslide.OpenSlide`` (see
``SlideLike``), so they can be tested with a small in-memory fake instead of a
multi-gigabyte file.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import Image

# Rule of thumb from optical microscopy: a 10x objective corresponds to ~1 um/px on a
# digital scanner, so "magnification" ~= 10 / (microns per pixel).
MICRONS_PER_PIXEL_AT_10X = 1.0

# Refuse to load a whole pyramid level larger than this into RAM (~200 MB as RGB).
MAX_OVERVIEW_PIXELS = 64_000_000


class SlideLike(Protocol):
    """The subset of ``openslide.OpenSlide`` used by this package."""

    @property
    def dimensions(self) -> tuple[int, int]: ...

    @property
    def level_count(self) -> int: ...

    @property
    def level_dimensions(self) -> tuple[tuple[int, int], ...]: ...

    @property
    def level_downsamples(self) -> tuple[float, ...]: ...

    @property
    def properties(self) -> Mapping[str, str]: ...

    def read_region(
        self, location: tuple[int, int], level: int, size: tuple[int, int]
    ) -> Image.Image: ...


def open_slide(path: str | Path) -> SlideLike:
    """Open a WSI with OpenSlide. Imported lazily so the rest of the package works without it."""
    import openslide

    return openslide.OpenSlide(str(path))


def microns_per_pixel(slide: SlideLike, fallback: float | None = None) -> float:
    """Level-0 resolution in um/px, read from the slide's metadata.

    OpenSlide exposes it as ``openslide.mpp-x`` / ``openslide.mpp-y``. If the file has
    no resolution metadata, ``fallback`` is used; without one this raises, because
    every physical size computed later would be silently wrong.
    """
    props = slide.properties
    try:
        mpp_x = float(props["openslide.mpp-x"])
        mpp_y = float(props["openslide.mpp-y"])
    except (KeyError, ValueError):
        if fallback is None:
            raise ValueError(
                "slide has no openslide.mpp-x/mpp-y metadata; pass an explicit fallback um/px"
            ) from None
        return float(fallback)
    if mpp_x <= 0 or mpp_y <= 0:
        raise ValueError(f"invalid resolution in slide metadata: {mpp_x} x {mpp_y} um/px")
    return (mpp_x + mpp_y) / 2


@dataclass(frozen=True)
class LevelInfo:
    """One level of the pyramid, with its physical resolution."""

    level: int
    width: int
    height: int
    downsample: float
    mpp: float

    @property
    def magnification(self) -> float:
        """Approximate equivalent objective magnification (40x, 20x, 10x, ...)."""
        return MICRONS_PER_PIXEL_AT_10X * 10 / self.mpp


def describe_levels(slide: SlideLike, fallback_mpp: float | None = None) -> list[LevelInfo]:
    """Size, downsample factor and um/px of every pyramid level."""
    mpp0 = microns_per_pixel(slide, fallback_mpp)
    return [
        LevelInfo(level, w, h, ds, mpp0 * ds)
        for level, ((w, h), ds) in enumerate(
            zip(slide.level_dimensions, slide.level_downsamples, strict=True)
        )
    ]


def level_for_mpp(levels: list[LevelInfo], target_mpp: float, tolerance: float = 0.05) -> int:
    """The coarsest level that is still at least as sharp as ``target_mpp``.

    Reading from a level that is finer than needed and shrinking is accurate; reading
    from a coarser one and enlarging would invent detail. ``tolerance`` absorbs small
    rounding differences (e.g. 0.972 um/px is accepted for a 0.97 target).
    """
    candidates = [info for info in levels if info.mpp <= target_mpp * (1 + tolerance)]
    if not candidates:
        finest = min(info.mpp for info in levels)
        raise ValueError(f"target {target_mpp} um/px is finer than the slide's {finest:.3f} um/px")
    return max(candidates, key=lambda info: info.mpp).level


def to_rgb(region: Image.Image) -> np.ndarray:
    """Convert an OpenSlide RGBA region to RGB, compositing transparent pixels onto white.

    OpenSlide returns fully transparent pixels for areas the scanner never captured;
    dropping alpha naively would turn them black, which looks like dense tissue.
    """
    rgba = region.convert("RGBA")
    background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    return np.asarray(Image.alpha_composite(background, rgba).convert("RGB"))


def read_overview(
    slide: SlideLike, target_mpp: float, fallback_mpp: float | None = None
) -> tuple[np.ndarray, float]:
    """The whole slide downsampled to roughly ``target_mpp`` um/px.

    Returns the RGB image and its downsample factor relative to level 0, so that
    overview pixel (x, y) covers level-0 pixels (x * factor, y * factor).
    """
    levels = describe_levels(slide, fallback_mpp)
    info = levels[level_for_mpp(levels, target_mpp)]
    if info.width * info.height > MAX_OVERVIEW_PIXELS:
        raise ValueError(
            f"level {info.level} is {info.width}x{info.height} px; choose a coarser target_mpp"
        )
    image = to_rgb(slide.read_region((0, 0), info.level, (info.width, info.height)))
    width0, height0 = slide.dimensions
    scale = info.mpp / target_mpp
    size = (max(1, round(info.width * scale)), max(1, round(info.height * scale)))
    if size != (info.width, info.height):
        image = np.asarray(Image.fromarray(image).resize(size, Image.Resampling.LANCZOS))
    return image, width0 / image.shape[1]
