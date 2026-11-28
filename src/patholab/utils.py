"""Small shared helpers: config loading, seeding, device selection."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open() as f:
        return yaml.safe_load(f)


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and PyTorch RNGs.

    Note: some GPU/MPS kernels are non-deterministic, so runs on an accelerator
    can still differ slightly between executions.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device() -> torch.device:
    """Prefer CUDA, then Apple MPS, then fall back to CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
