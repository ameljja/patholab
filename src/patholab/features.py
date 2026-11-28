"""Extract frozen-backbone features for PCam patches and store them in HDF5.

Usage:
    uv run python -m patholab.features --config configs/probe_phikon.yaml

Writes outputs/features/<extractor>_<split>.h5 with datasets:
    features (N, D) float32, labels (N,) int64, indices (N,) int64 (rows in the PCam split)
Features are written batch by batch, so memory use stays flat.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.transforms import v2

from patholab.datasets.pcam import PCamDataset, balanced_subset, load_labels
from patholab.models.feature_extractors import build_extractor
from patholab.utils import get_device, load_config, seed_everything


def feature_transform(fcfg: dict[str, Any]) -> v2.Compose:
    """Resize to the backbone's input size and normalise; no augmentation."""
    size = fcfg["input_size"]
    return v2.Compose(
        [
            v2.ToImage(),
            v2.Resize((size, size), interpolation=v2.InterpolationMode.BICUBIC, antialias=True),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=fcfg["normalize_mean"], std=fcfg["normalize_std"]),
        ]
    )


def features_path(cfg: dict[str, Any], split: str) -> Path:
    fcfg = cfg["features"]
    return Path(fcfg["out_dir"]) / f"{fcfg['extractor']}_{split}.h5"


def split_indices(cfg: dict[str, Any], split: str) -> np.ndarray:
    """Same class-balanced subset as in training (same seed), so results are comparable."""
    rng = np.random.default_rng(cfg["seed"])
    n = cfg["data"].get(f"{split}_samples")
    return balanced_subset(load_labels(cfg["data"]["dir"], split), n, rng)


@torch.no_grad()
def extract_split(
    cfg: dict[str, Any], split: str, model: nn.Module, device: torch.device, out: Path
) -> None:
    fcfg = cfg["features"]
    ds = PCamDataset(cfg["data"]["dir"], split, split_indices(cfg, split), feature_transform(fcfg))
    workers = cfg["data"].get("num_workers", 0)
    loader = DataLoader(ds, batch_size=fcfg["batch_size"], num_workers=workers)

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".h5.part")
    t0, done = time.perf_counter(), 0
    with h5py.File(tmp, "w") as f:
        feats = None
        for x, _ in loader:
            batch = model(x.to(device)).float().cpu().numpy()
            if feats is None:
                feats = f.create_dataset("features", (len(ds), batch.shape[1]), dtype="float32")
            feats[done : done + len(batch)] = batch
            done += len(batch)
            print(f"\r  {split}: {done:,}/{len(ds):,}", end="", flush=True)
        f["labels"] = ds.labels
        f["indices"] = ds.indices
        for key in ("extractor", "hf_repo", "hf_revision", "input_size"):
            if key in fcfg:
                f.attrs[key] = fcfg[key]
    tmp.replace(out)
    print(f"  ({done / (time.perf_counter() - t0):.0f} img/s) -> {out}")


def load_features(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with h5py.File(path, "r") as f:
        return f["features"][:], f["labels"][:], f["indices"][:]


def run(cfg: dict[str, Any], overwrite: bool = False) -> None:
    seed_everything(cfg["seed"])
    device = get_device()
    model = build_extractor(cfg["features"]).to(device)
    print(f"extractor: {cfg['features']['extractor']}, device: {device}")
    for split in ("train", "valid", "test"):
        out = features_path(cfg, split)
        if out.exists() and not overwrite:
            print(f"  skip {split} (exists: {out})")
            continue
        extract_split(cfg, split, model, device, out)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    run(load_config(args.config), overwrite=args.overwrite)


if __name__ == "__main__":
    main()
