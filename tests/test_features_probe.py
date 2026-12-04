"""Feature extraction + linear probe on synthetic PCam-shaped data (offline, CPU)."""

import json

import h5py
import joblib
import numpy as np
import pytest
import torch

from patholab import features, linear_probe
from patholab.datasets.pcam import pcam_file
from patholab.metrics import load_predictions

N_FAKE = 24


@pytest.fixture
def fake_pcam(tmp_path):
    """Label-dependent images (bright = tumour) so a linear probe can learn something."""
    rng = np.random.default_rng(0)
    for split in ("train", "valid", "test"):
        y = (np.arange(N_FAKE) % 2).astype(np.uint8)
        x = rng.integers(0, 100, (N_FAKE, 96, 96, 3), dtype=np.uint8) + (y * 150)[
            :, None, None, None
        ].astype(np.uint8)
        with h5py.File(pcam_file(tmp_path, split, "x"), "w") as f:
            f["x"] = x
        with h5py.File(pcam_file(tmp_path, split, "y"), "w") as f:
            f["y"] = y.reshape(-1, 1, 1, 1)
    return tmp_path


def make_cfg(data_dir, out_dir) -> dict:
    return {
        "run_name": "probe_test",
        "seed": 0,
        "data": {
            "dir": str(data_dir),
            "train_samples": 16,
            "valid_samples": None,
            "test_samples": None,
            "num_workers": 0,
        },
        "features": {
            "extractor": "resnet50",
            "pretrained": False,
            "out_dir": str(out_dir / "features"),
            "input_size": 64,
            "normalize_mean": [0.485, 0.456, 0.406],
            "normalize_std": [0.229, 0.224, 0.225],
            "batch_size": 8,
        },
        "probe": {"C_grid": [0.01, 1.0], "max_iter": 500},
        "eval": {"threshold": 0.5},
    }


def test_extract_and_probe(fake_pcam, tmp_path, monkeypatch):
    monkeypatch.setattr(features, "get_device", lambda: torch.device("cpu"))
    cfg = make_cfg(fake_pcam, tmp_path)
    features.run(cfg)

    x, y, idx = features.load_features(features.features_path(cfg, "train"))
    assert x.shape == (16, 2048) and x.dtype == np.float32
    assert np.bincount(y).tolist() == [8, 8]
    assert np.array_equal(y, idx % 2)  # labels stay aligned with PCam row indices

    out_root = tmp_path / "outputs"
    metrics = linear_probe.run(cfg, out_root=out_root)
    run_dir = out_root / "probe_test"
    saved = json.loads((run_dir / "metrics.json").read_text())
    assert saved["best_C"] in cfg["probe"]["C_grid"] and len(saved["search"]) == 2
    assert metrics["test"]["auc"] > 0.9  # brightness makes the toy task linearly separable
    preds = load_predictions(run_dir, "test")
    assert len(preds["y_prob"]) == N_FAKE
    assert (run_dir / "confusion_matrix.png").exists()
    saved_probe = joblib.load(linear_probe.probe_path(run_dir))
    x_te, _, _ = features.load_features(features.features_path(cfg, "test"))
    assert np.allclose(saved_probe.predict_proba(x_te)[:, 1], preds["y_prob"])


def test_existing_features_are_skipped(fake_pcam, tmp_path, monkeypatch):
    monkeypatch.setattr(features, "get_device", lambda: torch.device("cpu"))
    cfg = make_cfg(fake_pcam, tmp_path)
    for split in ("train", "valid", "test"):
        path = features.features_path(cfg, split)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")
    monkeypatch.setattr(
        features, "extract_split", lambda *a, **k: pytest.fail("should not re-extract")
    )
    features.run(cfg)


def test_unknown_extractor():
    from patholab.models.feature_extractors import build_extractor

    with pytest.raises(ValueError):
        build_extractor({"extractor": "nope"})
