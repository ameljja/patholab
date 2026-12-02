"""Macenko stain normalisation for H&E images.

Light passing through a stained section is absorbed by each dye. By the Beer-Lambert
law, *optical density* OD = -log(I / I0) is linear in the amount of dye, so every pixel's
OD is a mix of two fixed colour vectors (haematoxylin and eosin) weighted by the
concentration of each dye at that point:

    OD(pixel) = H_vector * c_H(pixel) + E_vector * c_E(pixel)

Macenko et al. (ISBI 2009) estimate the two stain vectors of an image from the plane
spanned by its tissue pixels' OD values. Normalising then means: unmix an image into
concentrations with its own stain vectors, rescale them, and remix with the vectors of
a reference image. Morphology (the concentrations) stays, only the colour changes.

Reference: M. Macenko et al., "A method for normalizing histology slides for
quantitative analysis", ISBI 2009.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# Brightness of unstained glass in an 8-bit image (I0 in Beer-Lambert). Slightly below
# 255 so that the brightest background pixels map to zero OD rather than negative.
BACKGROUND_INTENSITY = 240.0

# Commonly used H&E reference from the original Macenko implementation: unit OD vectors
# (columns: haematoxylin, eosin; rows: R, G, B) and 99th-percentile concentrations.
REFERENCE_STAINS = np.array([[0.5626, 0.2159], [0.7201, 0.8012], [0.4062, 0.5581]])
REFERENCE_MAX_CONCENTRATIONS = np.array([1.9705, 1.0308])


def rgb_to_od(rgb: np.ndarray, background: float = BACKGROUND_INTENSITY) -> np.ndarray:
    """Optical density of a uint8 RGB image, shape ``(..., 3)``, clipped at 0."""
    intensity = np.maximum(rgb.astype(np.float64), 1.0)
    return np.maximum(-np.log(intensity / background), 0.0)


def od_to_rgb(od: np.ndarray, background: float = BACKGROUND_INTENSITY) -> np.ndarray:
    """Inverse of ``rgb_to_od``, back to uint8 RGB."""
    return np.clip(background * np.exp(-od), 0, 255).astype(np.uint8)


def estimate_stains(
    rgb: np.ndarray, *, od_threshold: float = 0.15, angle_percentile: float = 1.0
) -> np.ndarray:
    """Estimate the ``(3, 2)`` matrix of unit OD vectors (columns: H, E) of an image.

    ``od_threshold`` drops background pixels (OD below it in any channel); the stain
    vectors are the directions at the ``angle_percentile`` / ``100 - angle_percentile``
    extremes of the tissue pixels' angle in the plane of the two main OD directions,
    which is robust to a few outliers.
    """
    od = rgb_to_od(rgb).reshape(-1, 3)
    tissue = od[np.all(od > od_threshold, axis=1)]
    if len(tissue) < 10:
        raise ValueError("too few stained pixels to estimate stain vectors")
    # The two eigenvectors with the largest eigenvalues span the H&E plane.
    _, eigvecs = np.linalg.eigh(np.cov(tissue, rowvar=False))
    plane = eigvecs[:, [2, 1]]
    plane *= np.where(plane.sum(axis=0) < 0, -1.0, 1.0)  # make both point into positive OD
    projected = tissue @ plane
    angles = np.arctan2(projected[:, 1], projected[:, 0])
    low, high = np.percentile(angles, [angle_percentile, 100 - angle_percentile])
    v1 = plane @ np.array([np.cos(low), np.sin(low)])
    v2 = plane @ np.array([np.cos(high), np.sin(high)])
    # Haematoxylin absorbs more red light than eosin does.
    stains = np.stack([v1, v2], axis=1) if v1[0] > v2[0] else np.stack([v2, v1], axis=1)
    stains = np.abs(stains)
    return stains / np.linalg.norm(stains, axis=0)


def concentrations(rgb: np.ndarray, stains: np.ndarray) -> np.ndarray:
    """Per-pixel dye amounts ``(N, 2)`` by least squares on OD = stains @ c."""
    od = rgb_to_od(rgb).reshape(-1, 3)
    conc, *_ = np.linalg.lstsq(stains, od.T, rcond=None)
    return conc.T


@dataclass(frozen=True)
class StainProfile:
    """The staining of an image or a whole slide: unit H&E vectors and dye amount scale."""

    stains: np.ndarray  # (3, 2), columns: haematoxylin, eosin
    max_concentrations: np.ndarray  # (2,), high percentile of each dye's concentration


def stain_profile(rgb: np.ndarray, max_percentile: float = 99.0) -> StainProfile:
    """Estimate the staining of ``rgb``.

    For a whole slide, pass many tiles stacked into one array (e.g. ``np.concatenate``
    along an axis): a profile estimated from many tiles is far more stable than one
    estimated per tile, and also works for pale tiles (fat, loose stroma) that hold
    too little stain to estimate anything on their own.
    """
    stains = estimate_stains(rgb)
    conc = concentrations(rgb, stains)
    return StainProfile(stains, np.percentile(conc, max_percentile, axis=0))


@dataclass
class MacenkoNormalizer:
    """Map the colours of any H&E image onto a reference staining.

    Defaults to the standard reference; call ``fit`` to use an image of your own as the
    reference instead.
    """

    target: StainProfile = field(
        default_factory=lambda: StainProfile(
            REFERENCE_STAINS.copy(), REFERENCE_MAX_CONCENTRATIONS.copy()
        )
    )
    max_percentile: float = 99.0

    def fit(self, rgb: np.ndarray) -> MacenkoNormalizer:
        """Use ``rgb`` (a tissue-rich image, or several tiles stacked) as the reference."""
        self.target = stain_profile(rgb, self.max_percentile)
        return self

    def transform(self, rgb: np.ndarray, source: StainProfile | None = None) -> np.ndarray:
        """Return ``rgb`` re-stained with the reference colours (same shape, uint8).

        ``source`` is the staining of the slide the image comes from (see
        ``stain_profile``); if omitted it is estimated from ``rgb`` itself, which needs
        a reasonably stained image.
        """
        if source is None:
            source = stain_profile(rgb, self.max_percentile)
        conc = concentrations(rgb, source.stains)
        conc *= self.target.max_concentrations / np.maximum(source.max_concentrations, 1e-6)
        od = conc @ self.target.stains.T
        return od_to_rgb(od).reshape(rgb.shape)
