"""Tissue detection on a low-resolution overview of a slide.

Most of a slide is empty glass. Glass is bright and almost colourless, while H&E-stained
tissue is coloured, so the HSV *saturation* channel separates the two well.

On real slides the saturation histogram is not two balanced peaks: glass forms one narrow,
tall peak near zero, and tissue a long tail ranging from pale fat and loose stroma to
dense, strongly stained lymphoid tissue. Otsu's method then tends to split *pale* from
*dense* tissue and loses the pale part. The triangle method (Zack et al., 1977) is built
for exactly this shape (one dominant peak plus a tail) and cuts just at the foot of the
glass peak, so it is the default here; Otsu is kept for comparison.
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


def triangle_threshold(values: np.ndarray, bins: int = 256) -> float:
    """Triangle threshold: the foot of the dominant histogram peak, on its long-tail side.

    Draw a line from the highest bin to the last non-empty bin of the tail; the threshold
    is the bin farthest from that line. ``values`` must lie in [0, 1].
    """
    hist, edges = np.histogram(values.ravel(), bins=bins, range=(0.0, 1.0))
    if hist.sum() == 0:
        raise ValueError("cannot compute a threshold of an empty array")
    peak = int(np.argmax(hist))
    end = int(np.nonzero(hist)[0][-1])
    if end == peak:
        return float(edges[peak + 1])
    x = np.arange(peak, end + 1, dtype=np.float64)
    y = hist[peak : end + 1].astype(np.float64)
    # Distance (up to a constant factor) of each point from the peak-to-end line.
    distance = np.abs(
        (hist[end] - hist[peak]) * x - (end - peak) * y + end * hist[peak] - hist[end] * peak
    )
    return float(edges[peak + int(np.argmax(distance)) + 1])


THRESHOLDS = {"triangle": triangle_threshold, "otsu": otsu_threshold}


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
    method: str = "triangle",
    min_saturation: float = 0.02,
    max_darkness: float = 0.15,
    median_size: int = 3,
    closing_radius: int = 2,
    opening_radius: int = 2,
    min_area_px: int = 64,
) -> np.ndarray:
    """Boolean mask of tissue pixels in an RGB overview.

    Steps:
      1. saturation, median-filtered (``median_size``) to suppress JPEG noise;
      2. tissue = saturation above the ``method`` threshold ("triangle" or "otsu"), but
         never below ``min_saturation``, so a slide that is almost all glass does not
         turn compression noise into tissue;
      3. drop near-black pixels (brightness below ``max_darkness``): scanner borders and
         ink, which can be saturated without being tissue;
      4. closing fills small gaps (e.g. between fat cells), opening removes thin lines
         and dust;
      5. fill holes and remove connected regions smaller than ``min_area_px``.
    """
    if method not in THRESHOLDS:
        raise ValueError(f"unknown method {method!r}; choose from {sorted(THRESHOLDS)}")
    sat = saturation(rgb)
    if median_size > 1:
        sat = ndimage.median_filter(sat, size=median_size)
    threshold = max(THRESHOLDS[method](sat), min_saturation)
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


def stained_fraction(rgb: np.ndarray, min_saturation: float = 0.15) -> float:
    """Share of a tile's pixels that are clearly stained (HSV saturation above the cut-off).

    The tissue mask is computed at low resolution and, by design, includes fat and other
    loosely packed tissue. At tile resolution such tiles are mostly empty space between cell
    membranes; this measure tells them apart from cell-rich tiles, e.g. to skip or
    down-weight them.
    """
    return float((saturation(rgb) > min_saturation).mean())
