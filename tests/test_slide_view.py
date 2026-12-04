"""Viewer building blocks: drawing the heatmap, mapping clicks to tiles, zooming into a tile."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image
from test_wsi import PINK, FakeSlide, slide_image

from patholab import slide_view
from patholab.slide_view import SlideResult
from patholab.wsi.annotations import Polygon


def make_result(thumbnail_size=(64, 32)) -> SlideResult:
    """Tiles of 64 level-0 px over the pink tissue of ``slide_image`` (thumbnail at 8x)."""
    coords = np.array([(x, y) for y in (64, 128) for x in (128, 192, 256, 320)])
    prob = np.linspace(0.0, 1.0, len(coords)).astype(np.float32)
    heat = np.full((4, 8), np.nan, np.float32)
    heat[coords[:, 1] // 64, coords[:, 0] // 64] = prob
    width, height = thumbnail_size
    return SlideResult(
        name="s",
        coords=coords,
        prob=prob,
        tumour_fraction=(coords[:, 0] >= 256).astype(np.float32),
        heatmap=heat,
        extent=64.0,
        stride=64.0,
        overview_downsample=8.0,
        mpp0=0.25,
        thumbnail=np.full((height, width, 3), 240, np.uint8),
    )


def test_index_grid_and_tile_under_a_point():
    result = make_result()
    grid = result.tile_index_grid()
    assert grid.shape == (4, 8) and (grid >= 0).sum() == 8
    assert slide_view.tile_at(result, grid, 130, 70) == 0
    assert slide_view.tile_at(result, grid, 383, 191) == 7  # last pixel of the last tile
    assert slide_view.tile_at(result, grid, 10, 10) is None  # glass
    assert slide_view.tile_at(result, grid, 5000, 10) is None  # outside the slide


def test_click_on_cropped_resized_view_maps_back_to_level0():
    crop = (10, 4, 50, 28)  # 40 x 24 thumbnail px, shown at 400 x 240
    x0, y0 = slide_view.display_to_level0((200, 120), (400, 240), crop, overview_downsample=8)
    assert (x0, y0) == pytest.approx(((10 + 20) * 8, (4 + 12) * 8))


def test_tissue_crop_keeps_tiles_and_margin_inside_thumbnail():
    result = make_result()
    assert slide_view.tissue_crop(result, margin_tiles=0) == (16, 8, 48, 24)
    assert slide_view.tissue_crop(result, margin_tiles=10) == (0, 0, 64, 32)


def test_heatmap_rgba_fades_low_probabilities():
    rgba = slide_view.heatmap_rgba(np.array([[np.nan, 0.0, 0.5, 1.0]]), "inferno", opacity=0.8)
    assert rgba[0, :, 3].tolist() == [0, 0, 102, 204]


def test_render_overlay_colours_only_tiles_and_draws_outline():
    result = make_result()
    square = Polygon("Tumor", np.array([[256, 64], [384, 64], [384, 192], [256, 192]], float))
    plain = np.asarray(slide_view.render_overlay(result, opacity=0.0, colormap="inferno"))
    assert np.all(plain == 240)
    image = np.asarray(
        slide_view.render_overlay(result, opacity=1.0, colormap="inferno", polygons=[square])
    )
    assert image.shape == (32, 64, 3)
    assert np.all(image[2, 2] == 240)  # glass stays untouched
    assert not np.all(image[20, 44] == 240)  # high-P tile is coloured
    assert tuple(image[8, 40]) == (0, 229, 255)  # outline colour #00e5ff on the polygon edge
    cropped = slide_view.render_overlay(
        result, opacity=1.0, colormap="inferno", selected=3, crop=(16, 8, 48, 24)
    )
    assert cropped.size == (32, 16)


def test_zoom_reads_the_tile_and_its_context_from_the_slide():
    slide = FakeSlide(slide_image())
    result = make_result()
    full = slide_view.tile_full_resolution(slide, result, 0, out_px=64)
    assert full.shape == (64, 64, 3) and np.all(full == PINK)
    context = slide_view.tile_context(slide, result, 0, context_tiles=3, out_px=96)
    assert context.shape == (96, 96, 3)
    assert tuple(context[48, 48]) == PINK  # centre of the selected tile
    assert tuple(context[32, 48]) == (0, 255, 0)  # its green outline (tile = middle third)
    # The overview-scale read comes from a coarser pyramid level than the full-res one.
    wide = slide_view.read_region_at_mpp(slide, 0, 0, 256, out_px=64)
    assert wide.shape == (64, 64, 3)


def test_tile_outcomes():
    prob = np.array([0.9, 0.9, 0.1, 0.1])
    truth = np.array([True, False, True, False])
    assert slide_view.tile_outcomes(prob, truth, 0.5).tolist() == ["TP", "FP", "FN", "TN"]
    assert [slide_view.tile_outcome(p, t, 0.5) for p, t in zip(prob, truth, strict=True)] == [
        "TP",
        "FP",
        "FN",
        "TN",
    ]


def test_load_result_round_trip(tmp_path):
    result = make_result()
    d = tmp_path / "s"
    d.mkdir()
    np.savez_compressed(
        d / "tiles.npz",
        coords=result.coords,
        prob=result.prob,
        tumour_fraction=result.tumour_fraction,
        heatmap=result.heatmap,
        tile_extent=64.0,
        tile_stride=64.0,
        overview_downsample=8.0,
        mpp0=0.25,
    )
    Image.fromarray(result.thumbnail).save(d / "thumbnail.jpg")
    assert slide_view.list_result_slides(tmp_path) == ["s"]
    loaded = slide_view.load_result(tmp_path, "s")
    assert np.array_equal(loaded.coords, result.coords) and loaded.thumbnail.shape == (32, 64, 3)
