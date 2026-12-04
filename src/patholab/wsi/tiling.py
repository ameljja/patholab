"""Cutting a slide into fixed-size tiles at a chosen physical resolution, tissue only.

A slide is far too large to load at once (often > 1 gigapixel), so tiles are produced
lazily: ``iter_tiles`` only computes coordinates from the low-resolution tissue mask,
and pixels are read from the file one tile at a time with ``read_tile``.

Tiles are defined in physical units: ``tile_size`` pixels at ``target_mpp`` um/px.
Scanners differ slightly in resolution (CAMELYON16 level 0 is ~0.24 um/px in one
hospital and ~0.23 um/px in the other), so the same physical tile can need a slightly
different number of pixels on each slide; ``read_tile`` reads that region from the
nearest sharper pyramid level and resizes it to exactly ``tile_size``.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from PIL import Image

from patholab.wsi.slide import SlideLike, describe_levels, level_for_mpp, to_rgb


@dataclass(frozen=True)
class TileGrid:
    """How tiles of one slide are laid out and read."""

    tile_size: int  # output tile side, px
    target_mpp: float  # output resolution, um/px
    level: int  # pyramid level the pixels are read from
    read_size: int  # tile side at that level, px
    extent: float  # tile side in level-0 px
    stride: float  # distance between tile origins in level-0 px
    width0: int  # slide size at level 0
    height0: int


@dataclass(frozen=True)
class Tile:
    """A tile's top-left corner in level-0 pixels and the share of it covered by tissue."""

    x: int
    y: int
    tissue: float


def make_grid(
    slide: SlideLike,
    *,
    tile_size: int,
    target_mpp: float,
    overlap: float = 0.0,
    fallback_mpp: float | None = None,
) -> TileGrid:
    """Plan a tile grid; ``overlap`` is the fraction of a tile shared with its neighbour."""
    if tile_size <= 0:
        raise ValueError("tile_size must be positive")
    if not 0.0 <= overlap < 1.0:
        raise ValueError("overlap must be in [0, 1)")
    levels = describe_levels(slide, fallback_mpp)
    level = level_for_mpp(levels, target_mpp)
    extent = tile_size * target_mpp / levels[0].mpp
    read_size = max(1, round(tile_size * target_mpp / levels[level].mpp))
    width0, height0 = slide.dimensions
    return TileGrid(
        tile_size=tile_size,
        target_mpp=target_mpp,
        level=level,
        read_size=read_size,
        extent=extent,
        stride=extent * (1.0 - overlap),
        width0=width0,
        height0=height0,
    )


def iter_tiles(
    grid: TileGrid, mask: np.ndarray, mask_downsample: float, min_tissue: float = 0.5
) -> Iterator[Tile]:
    """Yield tiles whose tissue fraction (measured on ``mask``) is at least ``min_tissue``.

    ``mask`` is a boolean tissue mask of the whole slide whose pixel (x, y) covers level-0
    pixels (x * mask_downsample, y * mask_downsample). Only tiles lying fully inside the
    slide are produced, in row-major order. Nothing is read from the slide file here.
    """
    if not 0.0 <= min_tissue <= 1.0:
        raise ValueError("min_tissue must be in [0, 1]")
    fraction_of = MaskFraction(mask, mask_downsample)
    n_cols = (
        int((grid.width0 - grid.extent) // grid.stride) + 1 if grid.width0 >= grid.extent else 0
    )
    n_rows = (
        int((grid.height0 - grid.extent) // grid.stride) + 1 if grid.height0 >= grid.extent else 0
    )
    for row in range(n_rows):
        y = row * grid.stride
        for col in range(n_cols):
            x = col * grid.stride
            fraction = fraction_of(x, y, grid.extent)
            if fraction >= min_tissue:
                yield Tile(round(x), round(y), fraction)


class MaskFraction:
    """Share of any level-0 square covered by a low-resolution boolean mask, in O(1).

    ``mask`` pixel (x, y) covers level-0 pixels (x * mask_downsample, y * mask_downsample).
    Used for tissue (which tiles to keep) and for annotated tumour (a tile's true label).
    """

    def __init__(self, mask: np.ndarray, mask_downsample: float) -> None:
        # Prefix sums let us count mask pixels in any rectangle with four lookups.
        self._integral = np.pad(mask.astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        self._height, self._width = mask.shape
        self._downsample = mask_downsample

    def __call__(self, x: float, y: float, extent: float) -> float:
        ds, integral = self._downsample, self._integral
        top = min(self._height - 1, int(y / ds))
        bottom = max(top + 1, min(self._height, round((y + extent) / ds)))
        left = min(self._width - 1, int(x / ds))
        right = max(left + 1, min(self._width, round((x + extent) / ds)))
        covered = (
            integral[bottom, right]
            - integral[top, right]
            - integral[bottom, left]
            + integral[top, left]
        )
        return float(covered / ((bottom - top) * (right - left)))


def read_tile(slide: SlideLike, grid: TileGrid, tile: Tile) -> np.ndarray:
    """Read one tile as a ``(tile_size, tile_size, 3)`` uint8 RGB array."""
    region = slide.read_region((tile.x, tile.y), grid.level, (grid.read_size, grid.read_size))
    rgb = to_rgb(region)
    if grid.read_size != grid.tile_size:
        rgb = np.asarray(
            Image.fromarray(rgb).resize((grid.tile_size, grid.tile_size), Image.Resampling.LANCZOS)
        )
    return rgb
