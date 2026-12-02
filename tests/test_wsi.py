"""Offline tests for patholab.wsi on small synthetic slides (no WSI files needed)."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from patholab.wsi.slide import (
    describe_levels,
    level_for_mpp,
    microns_per_pixel,
    read_overview,
    to_rgb,
)
from patholab.wsi.stain import (
    MacenkoNormalizer,
    StainProfile,
    concentrations,
    estimate_stains,
    od_to_rgb,
    stain_profile,
)
from patholab.wsi.tiling import Tile, iter_tiles, make_grid, read_tile
from patholab.wsi.tissue import (
    otsu_threshold,
    saturation,
    stained_fraction,
    tissue_mask,
    triangle_threshold,
)

GLASS = (242, 240, 243)
PINK = (210, 120, 170)


class FakeSlide:
    """In-memory stand-in for openslide.OpenSlide: a level-0 image and 2x-downsampled levels."""

    def __init__(self, image: np.ndarray, mpp: float | None = 0.25, levels: int = 3):
        self._levels = [Image.fromarray(image).convert("RGBA")]
        for _ in range(levels - 1):
            prev = self._levels[-1]
            size = (max(1, prev.width // 2), max(1, prev.height // 2))
            self._levels.append(prev.resize(size, Image.Resampling.BOX))
        self.properties = (
            {} if mpp is None else {"openslide.mpp-x": str(mpp), "openslide.mpp-y": str(mpp)}
        )

    @property
    def dimensions(self) -> tuple[int, int]:
        return self._levels[0].size

    @property
    def level_count(self) -> int:
        return len(self._levels)

    @property
    def level_dimensions(self) -> tuple[tuple[int, int], ...]:
        return tuple(level.size for level in self._levels)

    @property
    def level_downsamples(self) -> tuple[float, ...]:
        width0 = self._levels[0].width
        return tuple(width0 / level.width for level in self._levels)

    def read_region(self, location, level, size):
        # Like OpenSlide: location is in level-0 pixels, size in pixels of `level`;
        # anything outside the slide is transparent.
        ds = self.level_downsamples[level]
        x, y = round(location[0] / ds), round(location[1] / ds)
        out = Image.new("RGBA", size, (0, 0, 0, 0))
        out.paste(self._levels[level].crop((x, y, x + size[0], y + size[1])), (0, 0))
        return out


def slide_image(width: int = 512, height: int = 256) -> np.ndarray:
    """Glass with one pink tissue rectangle covering x in [128, 384), y in [64, 192)."""
    image = np.empty((height, width, 3), dtype=np.uint8)
    image[:] = GLASS
    image[64:192, 128:384] = PINK
    return image


# --- slide ---------------------------------------------------------------------------


def test_levels_have_physical_resolution():
    slide = FakeSlide(slide_image())
    levels = describe_levels(slide)
    assert [info.mpp for info in levels] == [0.25, 0.5, 1.0]
    assert [round(info.magnification) for info in levels] == [40, 20, 10]
    assert (levels[2].width, levels[2].height) == (128, 64)


def test_missing_resolution_needs_explicit_fallback():
    slide = FakeSlide(slide_image(), mpp=None)
    with pytest.raises(ValueError, match="fallback"):
        microns_per_pixel(slide)
    assert microns_per_pixel(slide, fallback=0.24) == 0.24


def test_level_for_mpp_never_upsamples():
    levels = describe_levels(FakeSlide(slide_image()))
    assert level_for_mpp(levels, 1.0) == 2
    assert level_for_mpp(levels, 0.9) == 1  # level 2 (1.0 um/px) would be blurrier than asked
    assert level_for_mpp(levels, 0.97) == 2  # within the 5% tolerance
    assert level_for_mpp(levels, 4.0) == 2
    with pytest.raises(ValueError, match="finer"):
        level_for_mpp(levels, 0.1)


def test_transparent_pixels_become_white():
    region = Image.new("RGBA", (2, 1), (0, 0, 0, 0))
    region.putpixel((1, 0), (10, 20, 30, 255))
    assert to_rgb(region).tolist() == [[[255, 255, 255], [10, 20, 30]]]


def test_overview_scale_maps_back_to_level_zero():
    slide = FakeSlide(slide_image())
    overview, downsample = read_overview(slide, target_mpp=2.0)
    assert overview.shape == (32, 64, 3)
    assert downsample == 8.0
    # the tissue rectangle starts at level-0 x=128, i.e. overview x=16
    assert tuple(overview[16, 20]) == PINK
    assert tuple(overview[16, 10]) == GLASS


# --- tissue mask -----------------------------------------------------------------------


def brute_force_otsu(values: np.ndarray, candidates: np.ndarray) -> float:
    """Reference Otsu: try every cut and keep the one with the largest between-class variance."""

    def between(t: float) -> float:
        low, high = values[values <= t], values[values > t]
        if len(low) == 0 or len(high) == 0:
            return 0.0
        return len(low) * len(high) * (low.mean() - high.mean()) ** 2

    return float(max(candidates, key=between))


def test_otsu_matches_brute_force_and_separates_peaks():
    rng = np.random.default_rng(0)
    low = rng.normal(0.1, 0.02, 5000)
    high = rng.normal(0.6, 0.05, 5000)
    values = np.clip(np.concatenate([low, high]), 0, 1)
    threshold = otsu_threshold(values)
    assert threshold == pytest.approx(brute_force_otsu(values, np.linspace(0, 1, 257)[1:-1]))
    assert (low <= threshold).mean() > 0.99
    assert (high > threshold).mean() > 0.99


def test_triangle_keeps_the_pale_tail_that_otsu_cuts_off():
    # A slide-like histogram: a tall, narrow glass peak, pale tissue and dense tissue.
    rng = np.random.default_rng(0)
    glass = rng.normal(0.03, 0.005, 60_000)
    pale = rng.uniform(0.06, 0.2, 25_000)
    dense = rng.normal(0.45, 0.05, 15_000)
    values = np.clip(np.concatenate([glass, pale, dense]), 0, 1)
    triangle = triangle_threshold(values)
    assert (glass <= triangle).mean() > 0.99
    assert (pale > triangle).mean() > 0.95
    assert (pale > otsu_threshold(values)).mean() < 0.5


def test_triangle_of_a_single_value():
    assert triangle_threshold(np.full(100, 0.5)) == pytest.approx(0.5, abs=1 / 256)


def test_saturation_of_grey_is_zero():
    rgb = np.array([[[128, 128, 128], [255, 0, 0], [0, 0, 0]]], dtype=np.uint8)
    np.testing.assert_allclose(saturation(rgb), [[0.0, 1.0, 0.0]])


def test_tissue_mask_finds_tissue_and_ignores_specks_and_ink():
    image = slide_image()
    image[10:12, 10:12] = PINK  # dust speck, smaller than min_area_px
    image[220:240, 20:60] = (5, 5, 30)  # dark ink, saturated but not tissue
    mask = tissue_mask(image, min_area_px=16)
    assert (mask == tissue_mask(image, method="otsu", min_area_px=16)).all()
    expected = np.zeros(mask.shape, dtype=bool)
    expected[64:192, 128:384] = True
    assert (mask == expected).mean() > 0.995
    assert not mask[10:12, 10:12].any()
    assert not mask[220:240, 20:60].any()


def test_stained_fraction_separates_fat_from_cells():
    tile = np.empty((10, 10, 3), dtype=np.uint8)
    tile[:] = GLASS
    tile[:, :3] = PINK  # three stained columns, the rest empty space
    assert stained_fraction(tile) == pytest.approx(0.3)


def test_tissue_mask_rejects_unknown_method():
    with pytest.raises(ValueError, match="unknown method"):
        tissue_mask(slide_image(), method="kmeans")


# --- tiling ----------------------------------------------------------------------------


def test_grid_reads_from_sharper_level_and_resizes():
    slide = FakeSlide(slide_image())
    grid = make_grid(slide, tile_size=32, target_mpp=0.75)
    assert grid.level == 1  # 0.5 um/px: the coarsest level that is not blurrier than 0.75
    assert grid.read_size == 48  # 32 px at 0.75 um/px = 24 um = 48 px at 0.5 um/px
    assert grid.extent == 96  # = 96 px at level 0
    tile = read_tile(slide, grid, Tile(128, 64, 1.0))
    assert tile.shape == (32, 32, 3)
    assert tuple(tile[16, 16]) == PINK


def test_tiles_cover_only_tissue_and_stay_inside_the_slide():
    slide = FakeSlide(slide_image())
    overview, downsample = read_overview(slide, target_mpp=1.0)
    mask = tissue_mask(overview, min_area_px=4)
    grid = make_grid(slide, tile_size=16, target_mpp=1.0)  # 64 px at level 0
    tiles = list(iter_tiles(grid, mask, downsample, min_tissue=0.9))
    assert {(t.x, t.y) for t in tiles} == {(x, y) for x in (128, 192, 256, 320) for y in (64, 128)}
    assert all(t.tissue >= 0.9 for t in tiles)
    for t in tiles:
        assert np.all(read_tile(slide, grid, t) == PINK)


def test_overlap_and_min_tissue_zero_cover_the_whole_slide():
    slide = FakeSlide(slide_image(width=256, height=128))
    mask = np.zeros((16, 32), dtype=bool)
    grid = make_grid(slide, tile_size=64, target_mpp=0.25, overlap=0.5)
    tiles = list(iter_tiles(grid, mask, mask_downsample=8, min_tissue=0.0))
    xs = sorted({t.x for t in tiles})
    ys = sorted({t.y for t in tiles})
    assert xs == [0, 32, 64, 96, 128, 160, 192]
    assert ys == [0, 32, 64]
    assert all(t.x + 64 <= 256 and t.y + 64 <= 128 for t in tiles)


def test_grid_rejects_bad_parameters():
    slide = FakeSlide(slide_image())
    with pytest.raises(ValueError):
        make_grid(slide, tile_size=0, target_mpp=1.0)
    with pytest.raises(ValueError):
        make_grid(slide, tile_size=8, target_mpp=1.0, overlap=1.0)


# --- stain normalisation -----------------------------------------------------------------

STAINS_A = np.array([[0.65, 0.07], [0.70, 0.99], [0.29, 0.11]])  # Ruifrok & Johnston H&E
STAINS_B = np.array([[0.55, 0.25], [0.75, 0.80], [0.37, 0.55]])  # a bluer, pinker lab


def stained(stains: np.ndarray, conc: np.ndarray) -> np.ndarray:
    unit = stains / np.linalg.norm(stains, axis=0)
    return od_to_rgb(conc @ unit.T).reshape(64, 64, 3)


def random_concentrations(seed: int = 0) -> np.ndarray:
    """Mostly-mixed H&E concentrations plus some pure-H and pure-E pixels."""
    rng = np.random.default_rng(seed)
    conc = rng.uniform(0.2, 1.2, size=(64 * 64, 2))
    conc[:400, 1] = rng.uniform(0.0, 0.05, 400)  # nuclei: almost only haematoxylin
    conc[400:800, 0] = rng.uniform(0.0, 0.05, 400)  # stroma: almost only eosin
    return conc


def test_estimated_stains_match_the_true_ones():
    true = STAINS_A / np.linalg.norm(STAINS_A, axis=0)
    est = estimate_stains(stained(STAINS_A, random_concentrations()), od_threshold=0.0)
    cosines = np.sum(est * true, axis=0)
    assert np.all(cosines > 0.99), cosines


def test_concentrations_recover_the_mix():
    conc = random_concentrations()
    unit = STAINS_A / np.linalg.norm(STAINS_A, axis=0)
    recovered = concentrations(stained(STAINS_A, conc), unit)
    # uint8 rounding limits the precision
    assert np.abs(recovered - conc).mean() < 0.02


def test_normalisation_maps_one_lab_onto_another():
    conc = random_concentrations(seed=1)
    source = stained(STAINS_A, conc)
    reference = stained(STAINS_B, conc)
    normalizer = MacenkoNormalizer().fit(reference)
    result = normalizer.transform(source)
    assert result.shape == source.shape and result.dtype == np.uint8
    before = np.abs(source.astype(int) - reference).mean()
    after = np.abs(result.astype(int) - reference).mean()
    # Pure-eosin pixels have little red OD and fall under the standard 0.15 OD cut-off, so
    # the estimate is approximate; the colour error still drops several-fold.
    assert after < before / 3, (before, after)


def test_slide_profile_normalises_pale_tiles():
    conc = random_concentrations(seed=2)
    slide_profile = stain_profile(stained(STAINS_A, conc))
    pale = stained(STAINS_A, conc * 0.05)  # e.g. fat: almost no stain at all
    with pytest.raises(ValueError):
        MacenkoNormalizer().transform(pale)
    result = MacenkoNormalizer().transform(pale, source=slide_profile)
    assert result.shape == pale.shape
    assert isinstance(slide_profile, StainProfile)
    assert slide_profile.stains.shape == (3, 2)


def test_stain_estimation_needs_stained_pixels():
    with pytest.raises(ValueError, match="too few"):
        estimate_stains(np.full((8, 8, 3), 250, dtype=np.uint8))
