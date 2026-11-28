"""Train a patch classifier on PCam.

Usage:
    uv run python -m patholab.train --config configs/resnet18_pcam.yaml

Writes to outputs/<run_name>/:
    config.yaml            copy of the config used
    best.pt                weights with the best validation AUC
    metrics.json           per-epoch history + final test metrics
    confusion_matrix.png   test confusion matrix
    predictions_test.npz   per-patch test probabilities (used by the Streamlit app)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
import yaml
from torch import nn

from patholab.evaluate import make_loader, plot_confusion_matrix, predict
from patholab.metrics import compute_metrics, save_predictions
from patholab.models.factory import build_model
from patholab.utils import get_device, load_config, seed_everything


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
) -> float:
    model.train()
    total, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = loss_fn(model(x).squeeze(1), y)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(y)
        n += len(y)
    return total / n


def run(cfg: dict[str, Any], out_root: Path = Path("outputs")) -> dict[str, Any]:
    seed_everything(cfg["seed"])
    device = get_device()
    out_dir = out_root / cfg["run_name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"device: {device}, output: {out_dir}")

    data = cfg["data"]
    train_loader = make_loader(cfg, "train", data["train_samples"], train=True)
    valid_loader = make_loader(cfg, "valid", data["valid_samples"], train=False)
    print(f"train: {len(train_loader.dataset):,}  valid: {len(valid_loader.dataset):,}")

    model = build_model(cfg).to(device)
    tc = cfg["train"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=tc["epochs"])
    loss_fn = nn.BCEWithLogitsLoss()
    threshold = cfg["eval"]["threshold"]

    history, best_auc = [], -1.0
    for epoch in range(1, tc["epochs"] + 1):
        t0 = time.perf_counter()
        train_loss = train_one_epoch(model, train_loader, optimizer, loss_fn, device)
        scheduler.step()
        y, p = predict(model, valid_loader, device)
        valid = compute_metrics(y, p, threshold)
        history.append({"epoch": epoch, "train_loss": train_loss, **valid})
        is_best = valid["auc"] > best_auc
        if is_best:
            best_auc = valid["auc"]
            torch.save(model.state_dict(), out_dir / "best.pt")
        print(
            f"epoch {epoch}/{tc['epochs']}  loss {train_loss:.4f}  "
            f"valid AUC {valid['auc']:.4f}  acc {valid['accuracy']:.4f}  "
            f"({time.perf_counter() - t0:.0f}s){'  *best*' if is_best else ''}"
        )

    # Final, one-time evaluation on the held-out test set with the best checkpoint.
    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=device))
    test_loader = make_loader(cfg, "test", data["test_samples"], train=False)
    y, p = predict(model, test_loader, device)
    test = compute_metrics(y, p, threshold)
    save_predictions(out_dir, "test", test_loader.dataset.indices, y, p)
    print(f"TEST  AUC {test['auc']:.4f}  acc {test['accuracy']:.4f}  F1 {test['f1']:.4f}")

    metrics = {"run_name": cfg["run_name"], "device": str(device), "history": history, "test": test}
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    plot_confusion_matrix(
        test["confusion_matrix"], out_dir / "confusion_matrix.png", f"{cfg['run_name']} — test"
    )
    return metrics


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    run(load_config(args.config))


if __name__ == "__main__":
    main()
