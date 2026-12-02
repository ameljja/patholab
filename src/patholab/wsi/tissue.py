"""Tissue detection on a low-resolution overview of a slide.

Most of a slide is empty glass. Glass is bright and almost colourless, while H&E-stained
tissue is strongly coloured, so the HSV *saturation* channel separates the two well.
Otsu's method picks the threshold between the two peaks automatically, and a few
morphological steps clean up the result.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def otsu_threshold(values: np.ndarray, bins: int = 256) -> float:
    """Otsu's threshold: the cut that maximises the variance between the two classes.

    ``values`` must lie in [0, 1]. Returns a value in [0, 1].
    """
    hist, edges = np.histogram(values.ravel(), bins=bins, range=(0.0, 1.0))
    if hist.sum() == 0:
        raise ValueError("cannot compute a threshold of an empty array")
    centers = (edges[:-1] + edges[1:]) / 2
    weight_low = np.cumsum(hist)
    weight_high = weight_low[-1] - weight_low
    sum_low = np.cumsum(hist * centers)
    mean_low = np.divide(sum_low, weight_low, out=np.zeros_like(sum_low), where=weight_low > 0)
    mean_high = np.divide(
        sum_low[-1] - sum_low, weight_high, out=np.zeros_like(sum_low), where=weight_high > 0
    )
    between = weight_low * weight_high * (mean_low - mean_high) ** 2
    # The cut lies on the upper edge of the last bin that still belongs to the low class.
    return float(edges[int(np.argmax(between)) + 1])


def saturation(rgb: np.ndarray) -> np.ndarray:
    """HSV saturation in [0, 1] for a uint8 RGB image: (max - min) / max per pixel."""
    rgb = rgb.astype(np.float32)
    high = rgb.max(axis=-1)
    low = rgb.min(axis=-1)
    return np.divide(high - low, high, out=np.zeros_like(high), where=high > 0)


def _disk(radius: int) -> np.ndarray:
    y, x = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    return x * x + y * y <= radius * radius


def tissue_mask(
    rgb: np.ndarray,
    *,
    min_saturation: float = 0.05,
    max_darkness: float = 0.15,
    closing_radius: int = 2,
    opening_radius: int = 2,
    min_area_px: int = 64,
) -> np.ndarray:
    """Boolean mask of tissue pixels in an RGB overview.

    Steps:
      1. tissue = saturation above Otsu's threshold, but never below ``min_saturation``
         (on a slide that is almost all tissue or almost all glass, Otsu alone would
         split noise);
      2. drop near-black pixels (brightness below ``max_darkness``), i.e. scanner
         borders and ink, which can be saturated without being tissue;
      3. closing fills small gaps (e.g. pale fat between stained septa), opening
         removes isolated specks of dust;
      4. fill holes and remove connected regions smaller than ``min_area_px``.
    """
    sat = saturation(rgb)
    threshold = max(otsu_threshold(sat), min_saturation)
    brightness = rgb.max(axis=-1).astype(np.float32) / 255.0
    mask = (sat > threshold) & (brightness > max_darkness)
    if closing_radius > 0:
        mask = ndimage.binary_closing(mask, structure=_disk(closing_radius))
    if opening_radius > 0:
        mask = ndimage.binary_opening(mask, structure=_disk(opening_radius))
    mask = ndimage.binary_fill_holes(mask)
    labels, count = ndimage.label(mask)
    if count:
        areas = np.bincount(labels.ravel())
        keep = areas >= min_area_px
        keep[0] = False  # background label
        mask = keep[labels]
    return mask
