"""Tests for the PCam dataset, transforms, metrics and a tiny end-to-end training run.

All data is synthetic (written to tmp_path), so these tests need neither the real
dataset nor network access.
"""

import json

import h5py
import numpy as np
import pytest
import torch

from patholab.datasets.pcam import PCamDataset, balanced_subset, pcam_file
from patholab.datasets.transforms import RandomRot90, build_transforms
from patholab.evaluate import compute_metrics
from patholab.models.factory import build_model
from patholab.train import run

N_FAKE = 16


def tiny_config(data_dir) -> dict:
    return {
        "run_name": "tiny",
        "seed": 0,
        "data": {
            "dir": str(data_dir),
            "train_samples": 8,
            "valid_samples": None,
            "test_samples": None,
            "num_workers": 0,
        },
        "augment": {
            "rot90": True,
            "hflip": True,
            "vflip": True,
            "color_jitter": {"brightness": 0.1, "contrast": 0.1, "saturation": 0.1, "hue": 0.03},
        },
        "model": {
            "name": "resnet18",
            "pretrained": False,
            "normalize_mean": [0.485, 0.456, 0.406],
            "normalize_std": [0.229, 0.224, 0.225],
        },
        "train": {"epochs": 1, "batch_size": 4, "lr": 1e-3, "weight_decay": 0.0},
        "eval": {"batch_size": 8, "threshold": 0.5},
    }


@pytest.fixture
def fake_pcam(tmp_path):
    """Write PCam-shaped HDF5 files: image i is filled with value i, label alternates 0/1."""
    for split in ("train", "valid", "test"):
        x = np.stack([np.full((96, 96, 3), i, dtype=np.uint8) for i in range(N_FAKE)])
        y = (np.arange(N_FAKE) % 2).astype(np.uint8).reshape(-1, 1, 1, 1)
        with h5py.File(pcam_file(tmp_path, split, "x"), "w") as f:
            f["x"] = x
        with h5py.File(pcam_file(tmp_path, split, "y"), "w") as f:
            f["y"] = y
    return tmp_path


def test_dataset_reads_selected_indices(fake_pcam):
    ds = PCamDataset(fake_pcam, "valid", indices=np.array([3, 10]))
    assert len(ds) == 2
    img, label = ds[1]
    assert img.shape == (96, 96, 3) and int(img[0, 0, 0]) == 10
    assert label.item() == 0.0  # 10 % 2


def test_dataset_is_picklable_after_reading(fake_pcam):
    import pickle

    ds = PCamDataset(fake_pcam, "valid")
    ds[0]  # opens the HDF5 handle
    clone = pickle.loads(pickle.dumps(ds))
    assert int(clone[5][0][0, 0, 0]) == 5


def test_balanced_subset():
    labels = np.array([0] * 90 + [1] * 10)
    idx = balanced_subset(labels, 20, np.random.default_rng(0))
    assert len(idx) == 20 and np.bincount(labels[idx]).tolist() == [10, 10]
    assert len(balanced_subset(labels, None, np.random.default_rng(0))) == 100


def test_rot90_preserves_content():
    img = torch.arange(2 * 4 * 4).reshape(2, 4, 4)
    out = RandomRot90()(img)
    assert out.shape == img.shape and sorted(out.flatten().tolist()) == img.flatten().tolist()


@pytest.mark.parametrize("train", [True, False])
def test_transforms_output(train, tmp_path):
    t = build_transforms(tiny_config(tmp_path), train=train)
    out = t(np.random.default_rng(0).integers(0, 256, (96, 96, 3), dtype=np.uint8))
    assert out.shape == (3, 96, 96) and out.dtype == torch.float32


def test_eval_transform_is_deterministic(tmp_path):
    t = build_transforms(tiny_config(tmp_path), train=False)
    img = np.random.default_rng(0).integers(0, 256, (96, 96, 3), dtype=np.uint8)
    assert torch.equal(t(img), t(img))


def test_compute_metrics_known_values():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.6, 0.4, 0.9])
    m = compute_metrics(y, p, threshold=0.5)
    assert m["auc"] == pytest.approx(0.75)
    assert m["accuracy"] == pytest.approx(0.5)
    assert m["confusion_matrix"] == [[1, 1], [1, 1]]


def test_model_outputs_one_logit(tmp_path):
    model = build_model(tiny_config(tmp_path))
    assert model(torch.zeros(2, 3, 96, 96)).shape == (2, 1)


def test_training_smoke(fake_pcam, tmp_path, monkeypatch):
    monkeypatch.setattr("patholab.train.get_device", lambda: torch.device("cpu"))
    out_root = tmp_path / "outputs"
    metrics = run(tiny_config(fake_pcam), out_root=out_root)
    run_dir = out_root / "tiny"
    for name in ("config.yaml", "best.pt", "metrics.json", "confusion_matrix.png"):
        assert (run_dir / name).exists(), name
    saved = json.loads((run_dir / "metrics.json").read_text())
    assert saved["test"]["n"] == N_FAKE and len(saved["history"]) == 1
    assert 0.0 <= metrics["test"]["auc"] <= 1.0
