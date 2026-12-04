"""Stage 5 heatmap pipeline on a small synthetic slide (offline, CPU, no real model)."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch
from test_wsi import FakeSlide, slide_image
from torch import nn

from patholab import heatmap
from patholab.metrics import tile_agreement
from patholab.wsi.annotations import Polygon, rasterize, read_asap_xml
from patholab.wsi.tiling import MaskFraction, make_grid

PURPLE = (90, 40, 140)  # "tumour": darker, more haematoxylin-rich than the pink tissue

ASAP_XML = """<?xml version="1.0"?>
<ASAP_Annotations>
  <Annotations>
    <Annotation Name="A0" Type="Polygon" PartOfGroup="Tumor" Color="#F4FA58">
      <Coordinates>
        <Coordinate Order="0" X="256" Y="64" />
        <Coordinate Order="2" X="384" Y="192" />
        <Coordinate Order="1" X="384" Y="64" />
        <Coordinate Order="3" X="256" Y="192" />
      </Coordinates>
    </Annotation>
    {extra}
  </Annotations>
  <AnnotationGroups />
</ASAP_Annotations>
"""

EXCLUSION = """
    <Annotation Name="A1" Type="Polygon" PartOfGroup="_2" Color="#64FE2E">
      <Coordinates>
        <Coordinate Order="0" X="320" Y="64" /><Coordinate Order="1" X="384" Y="64" />
        <Coordinate Order="2" X="384" Y="128" /><Coordinate Order="3" X="320" Y="128" />
      </Coordinates>
    </Annotation>
    <Annotation Name="A2" Type="Dot" PartOfGroup="Notes" Color="#000000">
      <Coordinates><Coordinate Order="0" X="1" Y="1" /></Coordinates>
    </Annotation>
"""


def tumour_slide_image() -> np.ndarray:
    """Pink tissue at x in [128, 384), y in [64, 192); its right half is tumour."""
    image = slide_image()
    image[64:192, 256:384] = PURPLE
    return image


# --- annotations ---------------------------------------------------------------------


def test_asap_xml_orders_vertices_and_keeps_only_tumour_groups(tmp_path):
    path = tmp_path / "s.xml"
    path.write_text(ASAP_XML.format(extra=EXCLUSION))
    polygons = read_asap_xml(path)
    assert [p.group for p in polygons] == ["Tumor", "_2"]
    # Vertices are sorted by their Order attribute, not by position in the file.
    assert polygons[0].points.tolist() == [[256, 64], [384, 64], [384, 192], [256, 192]]
    assert polygons[1].is_exclusion and not polygons[0].is_exclusion


def test_rasterize_erases_exclusions_from_tumour(tmp_path):
    path = tmp_path / "s.xml"
    path.write_text(ASAP_XML.format(extra=EXCLUSION))
    # Exclusion listed first must still be erased after the tumour is drawn.
    polygons = list(reversed(read_asap_xml(path)))
    mask = rasterize(polygons, shape=(32, 64), downsample=8)  # 8 level-0 px per mask px
    assert mask[12, 36] and mask[20, 44]  # tumour, outside the exclusion
    assert not mask[12, 44]  # inside the exclusion
    assert not mask[12, 20]  # outside the tumour
    assert mask.sum() == pytest.approx(16 * 16 - 8 * 8, abs=24)  # edges rasterise +-1 px


def test_mask_fraction_matches_direct_count():
    rng = np.random.default_rng(0)
    mask = rng.random((40, 60)) > 0.6
    fraction_of = MaskFraction(mask, mask_downsample=4)
    for x, y, extent in [(0, 0, 32), (40, 24, 48), (200, 120, 36)]:
        expected = mask[y // 4 : (y + extent) // 4, x // 4 : (x + extent) // 4].mean()
        assert fraction_of(x, y, extent) == pytest.approx(expected)


# --- heatmap and scoring ------------------------------------------------------------------


def test_heatmap_grid_puts_each_tile_in_its_cell():
    grid = make_grid(FakeSlide(slide_image()), tile_size=16, target_mpp=1.0)  # 64 px at level 0
    coords = np.array([[128, 64], [320, 128]])
    heat = heatmap.heatmap_grid(grid, coords, np.array([0.2, 0.9]))
    assert heat.shape == (4, 8)
    assert heat[1, 2] == pytest.approx(0.2) and heat[2, 5] == pytest.approx(0.9)
    assert np.isnan(heat).sum() == 30


def test_tile_agreement_dice_and_iou():
    truth = np.array([1, 1, 1, 0, 0, 0])
    prob = np.array([0.9, 0.8, 0.1, 0.7, 0.2, 0.1])  # 2 TP, 1 FN, 1 FP
    out = tile_agreement(truth, prob, threshold=0.5)
    assert out["dice"] == pytest.approx(2 * 2 / (2 * 2 + 1 + 1))
    assert out["iou"] == pytest.approx(2 / 4)
    assert out["auc"] == pytest.approx(6.5 / 9)  # the 0.1 vs 0.1 pair is a tie


def test_tile_agreement_on_tumour_free_slide():
    truth = np.zeros(4)
    clean = tile_agreement(truth, np.array([0.1, 0.2, 0.3, 0.4]), 0.5)
    assert clean["dice"] is None and clean["iou"] is None and clean["specificity"] == 1.0
    noisy = tile_agreement(truth, np.array([0.1, 0.2, 0.3, 0.9]), 0.5)
    assert noisy["dice"] == 0.0 and noisy["false_positive_tiles"] == 1
    assert noisy["specificity"] == pytest.approx(0.75) and "auc" not in noisy


# --- whole pipeline -----------------------------------------------------------------------


class MeanColour(nn.Module):
    """Stand-in feature extractor: the mean R, G, B of a tile."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.mean(dim=(2, 3))


class DarknessProbe:
    """Stand-in probe: dark (purple) tiles are tumour."""

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        p = (x[:, 1] < 0.4).astype(float) * 0.9 + 0.05  # green channel: purple ~0.16, pink ~0.47
        return np.stack([1 - p, p], axis=1)


@pytest.fixture
def configs(tmp_path):
    wsi_cfg = {
        "data": {"fallback_mpp": None},
        "tissue_mask": {"overview_mpp": 2.0, "min_area_px": 4},
        "tiling": {"tile_size": 16, "target_mpp": 1.0, "overlap": 0.0, "min_tissue": 0.9},
    }
    fcfg = {
        "extractor": "fake",
        "input_size": 16,
        "normalize_mean": [0.0, 0.0, 0.0],
        "normalize_std": [1.0, 1.0, 1.0],
    }
    cfg = {
        "features_dir": str(tmp_path / "features"),
        "inference": {"batch_size": 3, "num_workers": 0},
        "heatmap": {
            "threshold": 0.5,
            "colormap": "inferno",
            "alpha": 0.6,
            "outline_color": "#00e5ff",
            "figure_width": 4,
            "stack_aspect": 1.6,
            "dpi": 40,
            "thumbnail_quality": 90,
        },
        "evaluation": {
            "annotation_mpp": 2.0,
            "min_tumour_fraction": 0.5,
            "report_thresholds": [0.5, 0.99],
        },
    }
    return cfg, wsi_cfg, fcfg


def test_process_slide_end_to_end_and_reuses_cached_features(configs, tmp_path):
    cfg, wsi_cfg, fcfg = configs
    slide = FakeSlide(tumour_slide_image())
    xml = tmp_path / "s.xml"
    xml.write_text(ASAP_XML.format(extra=""))
    calls = []

    def get_model():
        calls.append(1)
        return MeanColour(), torch.device("cpu")

    args = ("s", slide, lambda: slide, cfg, wsi_cfg, fcfg)
    out_dir = tmp_path / "out"
    metrics = heatmap.process_slide(*args, get_model, DarknessProbe(), xml, out_dir)

    assert metrics["n_tiles"] == 8  # 4 x 2 tiles of 64 level-0 px cover the tissue
    assert metrics["true_tumour_tiles"] == 4 and metrics["predicted_tumour_tiles"] == 4
    assert metrics["dice"] == pytest.approx(1.0) and metrics["iou"] == pytest.approx(1.0)
    assert metrics["auc"] == pytest.approx(1.0)
    assert metrics["by_threshold"]["0.99"]["false_negative_tiles"] == 4  # max P is 0.95
    assert metrics["tile_area_mm2"] == pytest.approx((64 * 0.25 / 1000) ** 2)
    json.dumps(metrics)  # must be serialisable as-is

    saved = np.load(out_dir / "s" / "tiles.npz")
    assert saved["prob"].shape == (8,) and saved["heatmap"].shape == (4, 8)
    assert np.nanmax(saved["heatmap"]) == pytest.approx(0.95)
    assert (out_dir / "s" / "overlay.png").stat().st_size > 0
    assert (out_dir / "s" / "thumbnail.jpg").stat().st_size > 0

    # Second run: features come from the cache, the model is never built.
    again = heatmap.process_slide(*args, get_model, DarknessProbe(), xml, out_dir)
    assert len(calls) == 1 and again["dice"] == metrics["dice"]


def test_slide_without_annotation_is_tumour_free(configs, tmp_path):
    cfg, wsi_cfg, fcfg = configs
    slide = FakeSlide(slide_image())  # all pink, no tumour

    def get_model():
        return MeanColour(), torch.device("cpu")

    metrics = heatmap.process_slide(
        "n", slide, lambda: slide, cfg, wsi_cfg, fcfg, get_model, DarknessProbe(), None, tmp_path
    )
    assert not metrics["annotated_tumour"] and metrics["true_tumour_tiles"] == 0
    assert metrics["predicted_tumour_tiles"] == 0 and metrics["specificity"] == 1.0
    assert metrics["dice"] is None


def test_tumour_fraction_of_a_tile_half_inside_the_outline():
    grid = make_grid(FakeSlide(slide_image()), tile_size=16, target_mpp=1.0)
    square = Polygon("Tumor", np.array([[256, 64], [384, 64], [384, 192], [256, 192]], float))
    coords = np.array([[224, 64], [256, 64], [128, 64]])  # half in, fully in, outside
    fractions = heatmap.tumour_fractions([square], grid, coords, mpp0=0.25, annotation_mpp=1.0)
    assert fractions == pytest.approx([0.5, 1.0, 0.0], abs=0.05)
