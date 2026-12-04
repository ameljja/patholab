"""Building blocks of the whole-slide viewer: load Stage 5 results, draw them, map clicks to tiles.

Nothing here runs a model: the viewer only shows what ``patholab.heatmap`` saved in
``outputs/<run>/<slide>/`` (tiles.npz, thumbnail.jpg). The slide file itself is opened only to
show a zoomed-in view of one tile. No PyTorch import, so the Streamlit app starts quickly.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from matplotlib import colormaps
from PIL import Image, ImageDraw

from patholab.wsi.annotations import Polygon
from patholab.wsi.slide import SlideLike, describe_levels, level_for_mpp, to_rgb


@dataclass(frozen=True)
class SlideResult:
    """Per-tile Stage 5 results of one slide (all coordinates in level-0 pixels)."""

    name: str
    coords: np.ndarray  # (N, 2) top-left (x, y) of each tile
    prob: np.ndarray  # (N,) tumour probability
    tumour_fraction: np.ndarray  # (N,) share of the tile inside the annotated tumour
    heatmap: np.ndarray  # (rows, cols) prob per grid cell, NaN where there is no tile
    extent: float  # tile side
    stride: float  # distance between neighbouring tiles
    overview_downsample: float  # thumbnail pixel = this many level-0 pixels
    mpp0: float  # level-0 um/px
    thumbnail: np.ndarray  # (H, W, 3) uint8

    def tile_index_grid(self) -> np.ndarray:
        """Same shape as ``heatmap``: index into ``coords`` of each cell's tile, -1 if none."""
        index = np.full(self.heatmap.shape, -1, dtype=np.int64)
        cols = np.rint(self.coords[:, 0] / self.stride).astype(int)
        rows = np.rint(self.coords[:, 1] / self.stride).astype(int)
        index[rows, cols] = np.arange(len(self.coords))
        return index


def list_result_slides(run_dir: Path) -> list[str]:
    """Slides of a heatmap run that have everything the viewer needs."""
    if not run_dir.is_dir():
        return []
    return sorted(
        d.name
        for d in run_dir.iterdir()
        if (d / "tiles.npz").exists() and (d / "thumbnail.jpg").exists()
    )


def load_result(run_dir: Path, name: str) -> SlideResult:
    with np.load(run_dir / name / "tiles.npz") as f:
        data = {k: f[k] for k in f.files}
    return SlideResult(
        name=name,
        coords=data["coords"],
        prob=data["prob"],
        tumour_fraction=data["tumour_fraction"],
        heatmap=data["heatmap"],
        extent=float(data["tile_extent"]),
        stride=float(data["tile_stride"]),
        overview_downsample=float(data["overview_downsample"]),
        mpp0=float(data["mpp0"]),
        thumbnail=np.asarray(Image.open(run_dir / name / "thumbnail.jpg").convert("RGB")),
    )


# --------------------------------------------------------------------------- drawing


def tissue_crop(result: SlideResult, margin_tiles: float) -> tuple[int, int, int, int]:
    """Thumbnail box (left, top, right, bottom) around all tiles, plus a margin.

    Slides are mostly glass; cropping to the tissue makes the part worth looking at bigger.
    """
    height, width = result.thumbnail.shape[:2]
    if len(result.coords) == 0:
        return 0, 0, width, height
    ds = result.overview_downsample
    pad = margin_tiles * result.extent
    left, top = (result.coords.min(axis=0) - pad) / ds
    right, bottom = (result.coords.max(axis=0) + result.extent + pad) / ds
    return (
        max(0, int(left)),
        max(0, int(top)),
        min(width, int(np.ceil(right))),
        min(height, int(np.ceil(bottom))),
    )


def heatmap_rgba(heat: np.ndarray, colormap: str, opacity: float) -> np.ndarray:
    """Colour each cell by its probability; opacity grows with it (NaN cells are transparent)."""
    rgba = colormaps[colormap](np.nan_to_num(heat))
    rgba[..., 3] = opacity * np.nan_to_num(heat)
    return (rgba * 255).round().astype(np.uint8)


def render_overlay(
    result: SlideResult,
    *,
    opacity: float,
    colormap: str,
    polygons: list[Polygon] = (),
    outline_color: str = "#00e5ff",
    selected: int | None = None,
    selected_color: str = "#00ff00",
    crop: tuple[int, int, int, int] | None = None,
) -> Image.Image:
    """Thumbnail with the heatmap, the annotated outline and the selected tile drawn on it."""
    ds = result.overview_downsample
    base = Image.fromarray(result.thumbnail).convert("RGBA")
    if opacity > 0:
        rows, cols = result.heatmap.shape
        size = (round(cols * result.stride / ds), round(rows * result.stride / ds))
        layer = Image.fromarray(heatmap_rgba(result.heatmap, colormap, opacity)).resize(
            size, Image.Resampling.NEAREST
        )
        canvas = Image.new("RGBA", base.size, (0, 0, 0, 0))
        canvas.paste(layer.crop((0, 0, *base.size)), (0, 0))
        base = Image.alpha_composite(base, canvas)
    draw = ImageDraw.Draw(base)
    for polygon in polygons:
        points = [tuple(p) for p in polygon.points / ds]
        draw.line([*points, points[0]], fill=outline_color, width=2)
    if selected is not None:
        x, y = result.coords[selected] / ds
        side = result.extent / ds
        pad = max(2.0, side)  # a 5-6 px tile would be invisible; draw a ring around it
        draw.rectangle(
            (x - pad, y - pad, x + side + pad, y + side + pad), outline=selected_color, width=2
        )
    image = base.convert("RGB")
    return image.crop(crop) if crop is not None else image


# --------------------------------------------------------------------------- clicks


def display_to_level0(
    point: tuple[float, float],
    display_size: tuple[int, int],
    crop: tuple[int, int, int, int],
    overview_downsample: float,
) -> tuple[float, float]:
    """Map a click on the displayed (cropped, resized) image to level-0 slide pixels."""
    left, top, right, bottom = crop
    sx = (right - left) / display_size[0]
    sy = (bottom - top) / display_size[1]
    return (left + point[0] * sx) * overview_downsample, (top + point[1] * sy) * overview_downsample


def tile_at(result: SlideResult, index_grid: np.ndarray, x0: float, y0: float) -> int | None:
    """Index of the tile under a level-0 point, or None (glass, or too little tissue)."""
    col, row = int(x0 // result.stride), int(y0 // result.stride)
    rows, cols = index_grid.shape
    if not (0 <= row < rows and 0 <= col < cols):
        return None
    i = int(index_grid[row, col])
    if i < 0:
        return None
    x, y = result.coords[i]
    inside = x <= x0 < x + result.extent and y <= y0 < y + result.extent
    return i if inside else None


# --------------------------------------------------------------------------- zoom


def read_region_at_mpp(
    slide: SlideLike, left: float, top: float, side0: float, out_px: int
) -> np.ndarray:
    """A square of ``side0`` level-0 px at (left, top), as an ``out_px`` RGB image.

    Read from the coarsest pyramid level that is still sharp enough, like a pathologist
    switching objectives, so that a wide context view does not read the full-resolution level.
    """
    levels = describe_levels(slide)
    target_mpp = side0 * levels[0].mpp / out_px
    info = levels[level_for_mpp(levels, target_mpp)]
    read_px = max(1, round(side0 / info.downsample))
    region = slide.read_region((round(left), round(top)), info.level, (read_px, read_px))
    image = Image.fromarray(to_rgb(region))
    return np.asarray(image.resize((out_px, out_px), Image.Resampling.LANCZOS))


def tile_context(
    slide: SlideLike, result: SlideResult, index: int, context_tiles: int, out_px: int
) -> np.ndarray:
    """The tile with its neighbourhood (``context_tiles`` tiles across), tile outlined."""
    x, y = result.coords[index]
    side0 = context_tiles * result.extent
    left = x + result.extent / 2 - side0 / 2
    top = y + result.extent / 2 - side0 / 2
    image = Image.fromarray(read_region_at_mpp(slide, left, top, side0, out_px))
    scale = out_px / side0
    box = ((x - left) * scale, (y - top) * scale)
    side = result.extent * scale
    ImageDraw.Draw(image).rectangle(
        (*box, box[0] + side, box[1] + side), outline="#00ff00", width=3
    )
    return np.asarray(image)


def tile_full_resolution(
    slide: SlideLike, result: SlideResult, index: int, out_px: int
) -> np.ndarray:
    """The tile itself at (close to) the scanner's full resolution: what a 40x objective shows."""
    x, y = result.coords[index]
    return read_region_at_mpp(slide, x, y, result.extent, out_px)


def tile_outcome(prob: float, is_tumour: bool, threshold: float) -> str:
    """TP / FP / FN / TN of one tile at a threshold."""
    predicted = prob >= threshold
    if predicted:
        return "TP" if is_tumour else "FP"
    return "FN" if is_tumour else "TN"


def tile_outcomes(prob: np.ndarray, truth: np.ndarray, threshold: float) -> np.ndarray:
    """Vectorised ``tile_outcome`` for all tiles of a slide."""
    predicted = prob >= threshold
    return np.select([predicted & truth, predicted, truth], ["TP", "FP", "FN"], default="TN")
