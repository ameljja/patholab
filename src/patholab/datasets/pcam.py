"""PatchCamelyon dataset with lazy HDF5 reading.

Images (7 GB for the train split) are never loaded into memory as a whole:
each __getitem__ reads a single 96x96x3 patch from disk. Labels are tiny and
are loaded eagerly.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

SPLITS = ("train", "valid", "test")


def pcam_file(data_dir: str | Path, split: str, kind: str) -> Path:
    """Path to a PCam HDF5 file; kind is 'x' (images) or 'y' (labels)."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}, expected one of {SPLITS}")
    return Path(data_dir) / f"camelyonpatch_level_2_split_{split}_{kind}.h5"


def load_labels(data_dir: str | Path, split: str) -> np.ndarray:
    with h5py.File(pcam_file(data_dir, split, "y"), "r") as f:
        return f["y"][:].reshape(-1).astype(np.int64)


def balanced_subset(labels: np.ndarray, n: int | None, rng: np.random.Generator) -> np.ndarray:
    """Pick n indices with (as close as possible) equal counts per class; None = all indices."""
    if n is None or n >= len(labels):
        return np.arange(len(labels))
    classes = np.unique(labels)
    per_class = n // len(classes)
    picked = [
        rng.choice(np.flatnonzero(labels == c), size=per_class, replace=False) for c in classes
    ]
    return np.sort(np.concatenate(picked))


class PCamDataset(Dataset):
    """Returns (image, label) where image is the transformed patch and label a float tensor."""

    def __init__(
        self,
        data_dir: str | Path,
        split: str,
        indices: np.ndarray | None = None,
        transform: Callable[[np.ndarray], torch.Tensor] | None = None,
    ) -> None:
        self.x_path = pcam_file(data_dir, split, "x")
        all_labels = load_labels(data_dir, split)
        self.indices = np.arange(len(all_labels)) if indices is None else np.asarray(indices)
        self.labels = all_labels[self.indices]
        self.transform = transform
        # The HDF5 handle is opened lazily in each DataLoader worker: h5py file
        # objects cannot be pickled or safely shared across processes.
        self._images: h5py.Dataset | None = None

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self._images is None:
            self._images = h5py.File(self.x_path, "r")["x"]
        image = self._images[self.indices[i]]  # (96, 96, 3) uint8
        if self.transform is not None:
            image = self.transform(image)
        return image, torch.tensor(self.labels[i], dtype=torch.float32)

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_images"] = None
        return state
