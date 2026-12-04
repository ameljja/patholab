"""Pathologists' tumour outlines from CAMELYON16, stored as ASAP XML.

Each ``<Annotation>`` is a polygon in level-0 pixel coordinates and belongs to a group
(``PartOfGroup``). In CAMELYON16 the groups ``Tumor``, ``_0`` and ``_1`` outline
metastases, while ``_2`` (used in some training slides) marks *exclusion* regions: normal
tissue lying inside a tumour outline, which must be cut out of it.

A slide without an XML file has no metastasis (that is how CAMELYON16 is distributed).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

TUMOUR_GROUPS = frozenset({"Tumor", "_0", "_1"})
EXCLUSION_GROUPS = frozenset({"_2", "Exclusion"})


@dataclass(frozen=True)
class Polygon:
    """One outline: its group and an ``(N, 2)`` array of level-0 (x, y) vertices."""

    group: str
    points: np.ndarray

    @property
    def is_exclusion(self) -> bool:
        return self.group in EXCLUSION_GROUPS


def read_asap_xml(path: str | Path) -> list[Polygon]:
    """Read the tumour and exclusion polygons of an ASAP annotation file.

    Annotations of other groups and degenerate outlines (fewer than 3 vertices) are skipped.
    """
    polygons = []
    for annotation in ET.parse(path).getroot().iter("Annotation"):
        group = annotation.get("PartOfGroup", "")
        if group not in TUMOUR_GROUPS | EXCLUSION_GROUPS:
            continue
        coords = sorted(annotation.iter("Coordinate"), key=lambda c: int(c.get("Order", 0)))
        points = np.array([(float(c.get("X")), float(c.get("Y"))) for c in coords])
        if len(points) >= 3:
            polygons.append(Polygon(group, points))
    return polygons


def rasterize(polygons: list[Polygon], shape: tuple[int, int], downsample: float) -> np.ndarray:
    """Boolean tumour mask of ``shape`` (rows, cols); pixel (x, y) covers level-0 pixels
    (x * downsample, y * downsample). Tumour polygons are filled first, then exclusions erased.
    """
    height, width = shape
    canvas = Image.new("1", (width, height), 0)
    draw = ImageDraw.Draw(canvas)
    ordered = sorted(polygons, key=lambda p: p.is_exclusion)  # tumour first, then exclusions
    for polygon in ordered:
        xy = [tuple(v) for v in polygon.points / downsample]
        draw.polygon(xy, fill=0 if polygon.is_exclusion else 1)
    return np.asarray(canvas, dtype=bool)
