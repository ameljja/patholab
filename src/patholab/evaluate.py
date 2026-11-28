"""Evaluation: predictions, metrics and confusion-matrix plot.

Usage (re-evaluate a trained run and store per-patch predictions for the app):
    uv run python -m patholab.evaluate --run outputs/resnet18_pcam --split test --save
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from patholab.datasets.pcam import PCamDataset, balanced_subset, load_labels
from patholab.datasets.transforms import build_transforms
from patholab.metrics import compute_metrics, save_predictions
from patholab.models.factory import build_model
from patholab.utils import get_device, load_config, seed_everything

CLASS_NAMES = ("no tumour", "tumour")


@torch.no_grad()
def predict(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    """Return (labels, tumour probabilities) for every sample in the loader."""
    model.eval()
    all_y, all_p = [], []
    for x, y in loader:
        logits = model(x.to(device)).squeeze(1)
        all_p.append(torch.sigmoid(logits).cpu().numpy())
        all_y.append(y.numpy())
    return np.concatenate(all_y).astype(int), np.concatenate(all_p)


def plot_confusion_matrix(cm: list[list[int]], path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm_arr = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(cm_arr, cmap="Blues")
    for (r, c), v in np.ndenumerate(cm_arr):
        color = "white" if v > cm_arr.max() / 2 else "black"
        ax.text(c, r, f"{v:,}\n({v / cm_arr[r].sum():.1%})", ha="center", va="center", color=color)
    ax.set_xticks([0, 1], CLASS_NAMES)
    ax.set_yticks([0, 1], CLASS_NAMES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def make_loader(cfg: dict[str, Any], split: str, n: int | None, train: bool) -> DataLoader:
    """Class-balanced subset of a split, wrapped in a DataLoader."""
    rng = np.random.default_rng(cfg["seed"])
    indices = balanced_subset(load_labels(cfg["data"]["dir"], split), n, rng)
    ds = PCamDataset(cfg["data"]["dir"], split, indices, build_transforms(cfg, train=train))
    workers = cfg["data"].get("num_workers", 0)
    return DataLoader(
        ds,
        batch_size=cfg["train"]["batch_size"] if train else cfg["eval"]["batch_size"],
        shuffle=train,
        num_workers=workers,
        persistent_workers=workers > 0,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained run on a PCam split.")
    parser.add_argument("--run", type=Path, required=True, help="outputs/<run> directory")
    parser.add_argument("--split", default="test", choices=["train", "valid", "test"])
    parser.add_argument(
        "--save", action="store_true", help="write outputs/<run>/predictions_<split>.npz"
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.run / "config.yaml")
    seed_everything(cfg["seed"])
    device = get_device()
    model = build_model({**cfg, "model": {**cfg["model"], "pretrained": False}})
    model.load_state_dict(torch.load(args.run / "best.pt", map_location="cpu"))
    model.to(device)

    loader = make_loader(cfg, args.split, cfg["data"].get(f"{args.split}_samples"), train=False)
    y, p = predict(model, loader, device)
    metrics = compute_metrics(y, p, cfg["eval"]["threshold"])
    print(json.dumps(metrics, indent=2))
    if args.save:
        path = save_predictions(args.run, args.split, loader.dataset.indices, y, p)
        print(f"saved {path}")


if __name__ == "__main__":
    main()
