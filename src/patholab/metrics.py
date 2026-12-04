"""Classification metrics and prediction files.

No PyTorch import here, so the Streamlit app can use it cheaply.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    (tn, fp), (fn, tp) = cm
    return {
        "auc": float(roc_auc_score(y_true, y_prob)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "sensitivity": float(tp / (tp + fn)) if tp + fn else 0.0,
        "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "threshold": threshold,
        "n": int(len(y_true)),
        # rows = true class, columns = predicted class: [[TN, FP], [FN, TP]]
        "confusion_matrix": cm.tolist(),
    }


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


def predictions_path(run_dir: Path, split: str) -> Path:
    return Path(run_dir) / f"predictions_{split}.npz"


def save_predictions(
    run_dir: Path, split: str, indices: np.ndarray, y_true: np.ndarray, y_prob: np.ndarray
) -> Path:
    """Store per-patch results; indices point into the split's HDF5 file."""
    path = predictions_path(run_dir, split)
    np.savez_compressed(path, indices=indices, y_true=y_true, y_prob=y_prob)
    return path


def load_predictions(run_dir: Path, split: str) -> dict[str, np.ndarray]:
    with np.load(predictions_path(run_dir, split)) as f:
        return {k: f[k] for k in ("indices", "y_true", "y_prob")}
