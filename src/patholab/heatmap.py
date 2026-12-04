"""Stage 5: tumour-probability heatmaps of whole-slide images.

Usage:
    uv run python -m patholab.heatmap --config configs/heatmap_phikon.yaml
    uv run python -m patholab.heatmap --config configs/heatmap_phikon.yaml --slides test_065

For every slide:
  1. tissue mask and tile grid, with the settings of ``configs/wsi.yaml`` (as in notebook 02);
  2. frozen features of every tissue tile, cached in ``outputs/features/wsi/`` (the slow step;
     the cache also feeds later stages, e.g. slide-level MIL);
  3. the Stage 3 linear probe turns each tile's features into a tumour probability;
  4. the probabilities form a heatmap, one cell per tile, drawn over the slide thumbnail;
  5. if the slide has a CAMELYON16 annotation, each tile also gets a true label (share of the
     tile inside the pathologists' outline) and the heatmap is scored against it (Dice, IoU).

Outputs: ``outputs/<run_name>/<slide>/{tiles.npz, overlay.png}`` and
``outputs/<run_name>/metrics.json``.
"""

from __future__ import annotations

import argparse
import functools
import json
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import h5py
import joblib
import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, Dataset

from patholab.features import feature_transform
from patholab.linear_probe import probe_path
from patholab.metrics import compute_metrics
from patholab.models.feature_extractors import build_extractor
from patholab.utils import get_device, load_config, seed_everything
from patholab.wsi.annotations import Polygon, rasterize, read_asap_xml
from patholab.wsi.slide import SlideLike, microns_per_pixel, open_slide, read_overview
from patholab.wsi.tiling import MaskFraction, Tile, TileGrid, iter_tiles, make_grid, read_tile
from patholab.wsi.tissue import tissue_mask

# --------------------------------------------------------------------------- tiles


def plan_tiles(
    slide: SlideLike, wsi_cfg: dict[str, Any]
) -> tuple[TileGrid, list[Tile], np.ndarray, float]:
    """Tile grid and tissue tiles of a slide, plus the overview used for the tissue mask."""
    fallback = wsi_cfg["data"].get("fallback_mpp")
    mask_cfg = dict(wsi_cfg["tissue_mask"])
    overview, overview_ds = read_overview(slide, mask_cfg.pop("overview_mpp"), fallback)
    mask = tissue_mask(overview, **mask_cfg)
    tcfg = wsi_cfg["tiling"]
    grid = make_grid(
        slide,
        tile_size=tcfg["tile_size"],
        target_mpp=tcfg["target_mpp"],
        overlap=tcfg["overlap"],
        fallback_mpp=fallback,
    )
    tiles = list(iter_tiles(grid, mask, overview_ds, tcfg["min_tissue"]))
    return grid, tiles, overview, overview_ds


class TileDataset(Dataset):
    """Tiles of one slide, read lazily. Each DataLoader worker opens its own slide handle."""

    def __init__(
        self,
        open_fn: Callable[[], SlideLike],
        grid: TileGrid,
        coords: np.ndarray,
        transform: Callable[[np.ndarray], torch.Tensor],
    ) -> None:
        self.open_fn, self.grid, self.coords, self.transform = open_fn, grid, coords, transform
        self._slide: SlideLike | None = None

    def __len__(self) -> int:
        return len(self.coords)

    def __getitem__(self, i: int) -> torch.Tensor:
        if self._slide is None:
            self._slide = self.open_fn()
        x, y = self.coords[i]
        tile = read_tile(self._slide, self.grid, Tile(int(x), int(y), 0.0))
        return self.transform(np.array(tile))  # writable copy: torch refuses read-only arrays


@torch.no_grad()
def extract_tile_features(
    dataset: TileDataset,
    model: nn.Module,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    label: str = "",
) -> np.ndarray:
    """``(N, D)`` float32 features of every tile, in dataset order."""
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers)
    chunks, done, t0 = [], 0, time.perf_counter()
    for x in loader:
        chunks.append(model(x.to(device)).float().cpu().numpy())
        done += len(x)
        rate = done / (time.perf_counter() - t0)
        print(f"\r  {label} features: {done:,}/{len(dataset):,} ({rate:.0f} tiles/s)", end="")
    print()
    return np.concatenate(chunks) if chunks else np.zeros((0, 0), np.float32)


def save_tile_features(
    path: Path, features: np.ndarray, coords: np.ndarray, tissue: np.ndarray, attrs: dict
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".h5.part")
    with h5py.File(tmp, "w") as f:
        f["features"] = features
        f["coords"] = coords  # level-0 (x, y) of each tile's top-left corner
        f["tissue"] = tissue
        for key, value in attrs.items():
            f.attrs[key] = value
    tmp.replace(path)


def load_tile_features(path: Path, coords: np.ndarray) -> np.ndarray | None:
    """Cached features, or None if the file was made for a different tile grid."""
    with h5py.File(path, "r") as f:
        if not np.array_equal(f["coords"][:], coords):
            return None
        return f["features"][:]


# --------------------------------------------------------------------------- heatmap + truth


def heatmap_grid(grid: TileGrid, coords: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Place per-tile values on a ``(rows, cols)`` array, one cell per grid position.

    Cells without a tile (glass, or too little tissue) are NaN.
    """
    n_cols = max(1, int((grid.width0 - grid.extent) // grid.stride) + 1)
    n_rows = max(1, int((grid.height0 - grid.extent) // grid.stride) + 1)
    heat = np.full((n_rows, n_cols), np.nan, dtype=np.float32)
    cols = np.rint(coords[:, 0] / grid.stride).astype(int)
    rows = np.rint(coords[:, 1] / grid.stride).astype(int)
    heat[rows, cols] = values
    return heat


def tumour_fractions(
    polygons: list[Polygon],
    grid: TileGrid,
    coords: np.ndarray,
    mpp0: float,
    annotation_mpp: float,
) -> np.ndarray:
    """Share of each tile lying inside the annotated tumour (0 for every tile if no polygons)."""
    if not polygons or len(coords) == 0:
        return np.zeros(len(coords), dtype=np.float32)
    downsample = annotation_mpp / mpp0
    shape = (int(np.ceil(grid.height0 / downsample)), int(np.ceil(grid.width0 / downsample)))
    fraction_of = MaskFraction(rasterize(polygons, shape, downsample), downsample)
    return np.array([fraction_of(x, y, grid.extent) for x, y in coords], dtype=np.float32)


def tile_agreement(truth: np.ndarray, prob: np.ndarray, threshold: float) -> dict[str, Any]:
    """Overlap of predicted and true tumour tiles.

    Dice = 2·|P∩T| / (|P|+|T|) and IoU = |P∩T| / |P∪T|, counted in tiles; both are None
    when neither the model nor the annotation marks any tile (nothing to overlap).
    """
    truth = truth.astype(bool)
    pred = prob >= threshold
    tp = int(np.sum(pred & truth))
    fp = int(np.sum(pred & ~truth))
    fn = int(np.sum(~pred & truth))
    union = tp + fp + fn
    out: dict[str, Any] = {
        "dice": 2 * tp / (2 * tp + fp + fn) if union else None,
        "iou": tp / union if union else None,
        "true_positive_tiles": tp,
        "false_positive_tiles": fp,
        "false_negative_tiles": fn,
    }
    if truth.any() and (~truth).any():
        m = compute_metrics(truth.astype(int), prob, threshold)
        out |= {k: m[k] for k in ("auc", "sensitivity", "specificity")}
    elif len(truth) and not truth.any():  # tumour-free slide: only false alarms can happen
        out["specificity"] = float(np.mean(~pred))
    return out


# --------------------------------------------------------------------------- figure


def plot_overlay(
    overview: np.ndarray,
    overview_ds: float,
    grid: TileGrid,
    heat: np.ndarray,
    polygons: list[Polygon],
    path: Path,
    title: str,
    hcfg: dict[str, Any],
) -> None:
    """Thumbnail with the true outline, and the same thumbnail with the heatmap on top.

    Each cell's opacity grows with its probability, so tissue the model considers normal
    stays visible underneath and only suspicious regions are coloured.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    n_rows, n_cols = heat.shape
    extent = (0, n_cols * grid.stride / overview_ds, n_rows * grid.stride / overview_ds, 0)
    height, width = overview.shape[:2]
    fig_w = hcfg["figure_width"]
    if width > hcfg["stack_aspect"] * height:  # very wide slide: panels one above the other
        layout, panel_w = (2, 1), fig_w
        fig_h = 2 * panel_w * height / width
    else:  # otherwise side by side
        layout, panel_w = (1, 2), fig_w / 2
        fig_h = panel_w * height / width
    fig, axes = plt.subplots(*layout, figsize=(fig_w, fig_h + 1.0), constrained_layout=True)
    for ax, with_heat in zip(axes, (False, True), strict=True):
        ax.imshow(overview)
        if with_heat:
            ax.imshow(
                np.ma.masked_invalid(heat),
                cmap=hcfg["colormap"],
                vmin=0.0,
                vmax=1.0,
                alpha=hcfg["alpha"] * np.nan_to_num(heat),
                extent=extent,
                interpolation="nearest",
            )
        for polygon in polygons:
            pts = np.vstack([polygon.points, polygon.points[:1]]) / overview_ds
            style = "--" if polygon.is_exclusion else "-"
            ax.plot(pts[:, 0], pts[:, 1], style, color=hcfg["outline_color"], linewidth=1.0)
        ax.set_xlim(0, width)
        ax.set_ylim(height, 0)
        ax.set_axis_off()
    axes[0].set_title("annotation (pathologists' outline)" if polygons else "no annotated tumour")
    axes[1].set_title("tumour probability per tile")
    scale = ScalarMappable(Normalize(0.0, 1.0), cmap=hcfg["colormap"])
    fig.colorbar(scale, ax=axes[1], shrink=0.6, label="P(tumour)")
    fig.suptitle(title)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=hcfg["dpi"])
    plt.close(fig)


# --------------------------------------------------------------------------- pipeline


def process_slide(
    name: str,
    slide: SlideLike,
    open_fn: Callable[[], SlideLike],
    cfg: dict[str, Any],
    wsi_cfg: dict[str, Any],
    fcfg: dict[str, Any],
    get_model: Callable[[], tuple[nn.Module, torch.device]],
    probe: Any,
    annotation: Path | None,
    out_dir: Path,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Run the whole pipeline on one slide and return its metrics."""
    icfg, hcfg, ecfg = cfg["inference"], cfg["heatmap"], cfg["evaluation"]
    mpp0 = microns_per_pixel(slide, wsi_cfg["data"].get("fallback_mpp"))
    grid, tiles, overview, overview_ds = plan_tiles(slide, wsi_cfg)
    coords = np.array([(t.x, t.y) for t in tiles], dtype=np.int64).reshape(-1, 2)
    tissue = np.array([t.tissue for t in tiles], dtype=np.float32)
    print(f"{name}: {len(tiles):,} tissue tiles of {grid.tile_size} px at {grid.target_mpp} um/px")

    cache = Path(cfg["features_dir"]) / f"{fcfg['extractor']}_{name}.h5"
    features = None
    if cache.exists() and not overwrite:
        features = load_tile_features(cache, coords)
        print(f"  features: cached ({cache})" if features is not None else "  cache is stale")
    if features is None:
        model, device = get_model()
        dataset = TileDataset(open_fn, grid, coords, feature_transform(fcfg))
        features = extract_tile_features(
            dataset, model, device, icfg["batch_size"], icfg["num_workers"], name
        )
        attrs = {f"grid_{k}": v for k, v in asdict(grid).items()}
        attrs |= {k: fcfg[k] for k in ("extractor", "hf_repo", "hf_revision") if k in fcfg}
        save_tile_features(cache, features, coords, tissue, attrs)

    prob = probe.predict_proba(features)[:, 1] if len(features) else np.zeros(0)
    heat = heatmap_grid(grid, coords, prob)

    polygons = read_asap_xml(annotation) if annotation is not None else []
    tumour = tumour_fractions(polygons, grid, coords, mpp0, ecfg["annotation_mpp"])
    truth = tumour >= ecfg["min_tumour_fraction"]

    tile_mm2 = (grid.extent * mpp0 / 1000) ** 2
    threshold = hcfg["threshold"]
    metrics = {
        "slide": name,
        "annotated_tumour": bool(polygons),
        "n_tiles": len(tiles),
        "tile_area_mm2": tile_mm2,
        "max_prob": float(prob.max()) if len(prob) else 0.0,
        "predicted_tumour_tiles": int(np.sum(prob >= threshold)),
        "predicted_tumour_mm2": float(np.sum(prob >= threshold) * tile_mm2),
        "true_tumour_tiles": int(truth.sum()),
        "true_tumour_mm2": float(truth.sum() * tile_mm2),
        "threshold": threshold,
        **tile_agreement(truth, prob, threshold),
        # The same scores at other thresholds: for understanding, not for choosing one on
        # test slides. Tiles were 50% tumour in PCam training, but ~0.1-10% on a slide.
        "by_threshold": {
            str(t): {
                k: v
                for k, v in tile_agreement(truth, prob, t).items()
                if k in ("dice", "iou", "false_positive_tiles", "false_negative_tiles")
            }
            for t in ecfg["report_thresholds"]
        },
    }

    slide_dir = out_dir / name
    slide_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        slide_dir / "tiles.npz",
        coords=coords,
        tissue=tissue,
        prob=prob.astype(np.float32),
        tumour_fraction=tumour,
        heatmap=heat,
        tile_extent=grid.extent,
        tile_stride=grid.stride,
        overview_downsample=overview_ds,
        mpp0=mpp0,
    )
    plot_overlay(overview, overview_ds, grid, heat, polygons, slide_dir / "overlay.png", name, hcfg)
    return metrics


def _format(value: Any) -> str:
    return "—" if value is None else f"{value:.3f}" if isinstance(value, float) else str(value)


def run(cfg: dict[str, Any], slides: list[str] | None = None, overwrite: bool = False) -> dict:
    seed_everything(cfg["seed"])
    wsi_cfg = load_config(cfg["wsi_config"])
    probe_cfg = load_config(cfg["probe"]["config"])
    fcfg = probe_cfg["features"]
    probe = joblib.load(probe_path(Path(cfg["probe"]["run_dir"])))

    @functools.cache
    def get_model() -> tuple[nn.Module, torch.device]:
        device = get_device()
        print(f"extractor: {fcfg['extractor']}, device: {device}")
        return build_extractor(fcfg).to(device), device

    data_dir = Path(wsi_cfg["data"]["dir"])
    out_dir = Path("outputs") / cfg["run_name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    metrics_file = out_dir / "metrics.json"
    results = json.loads(metrics_file.read_text())["slides"] if metrics_file.exists() else {}

    for name in slides or wsi_cfg["data"]["slides"]:
        path = data_dir / f"{name}.tif"
        xml = data_dir / f"{name}.xml"
        open_fn = functools.partial(open_slide, path)
        results[name] = process_slide(
            name,
            open_fn(),
            open_fn,
            cfg,
            wsi_cfg,
            fcfg,
            get_model,
            probe,
            xml if xml.exists() else None,
            out_dir,
            overwrite,
        )
        r = results[name]
        print(
            f"  max P {r['max_prob']:.3f}  predicted {r['predicted_tumour_mm2']:.2f} mm2"
            f"  true {r['true_tumour_mm2']:.2f} mm2  Dice {_format(r['dice'])}"
            f"  IoU {_format(r['iou'])}  tile AUC {_format(r.get('auc'))}"
        )
        summary = {"run_name": cfg["run_name"], "slides": results}
        metrics_file.write_text(json.dumps(summary, indent=2))
    return results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Tumour-probability heatmaps of WSIs.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--slides", nargs="+", help="slide names (default: all in wsi config)")
    parser.add_argument("--overwrite", action="store_true", help="recompute cached features")
    args = parser.parse_args(argv)
    run(load_config(args.config), args.slides, args.overwrite)


if __name__ == "__main__":
    main()
