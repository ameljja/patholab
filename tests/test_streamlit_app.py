"""Smoke tests for the Streamlit viewer using synthetic data and predictions."""

from pathlib import Path

import h5py
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from patholab.datasets.pcam import pcam_file
from patholab.metrics import save_predictions

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


@pytest.fixture
def fake_env(tmp_path, monkeypatch):
    data_dir, outputs = tmp_path / "data", tmp_path / "outputs"
    data_dir.mkdir()
    n = 40
    with h5py.File(pcam_file(data_dir, "test", "x"), "w") as f:
        f["x"] = np.random.default_rng(0).integers(0, 256, (n, 96, 96, 3), dtype=np.uint8)
    run_dir = outputs / "fake_run"
    run_dir.mkdir(parents=True)
    y = np.arange(n) % 2
    p = np.linspace(0.01, 0.99, n)
    save_predictions(run_dir, "test", np.arange(n)[::-1], y, p)  # unsorted indices on purpose
    monkeypatch.setenv("PATHOLAB_DATA", str(data_dir))
    monkeypatch.setenv("PATHOLAB_OUTPUTS", str(outputs))
    return outputs


def test_app_renders_gallery_and_metrics(fake_env):
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert [m.label for m in at.metric][:2] == ["AUC", "Accuracy"]


@pytest.mark.parametrize("choice", ["Missed tumours (FN)", "False alarms (FP)"])
def test_app_error_filters(fake_env, choice):
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.sidebar.radio[0].set_value(choice).run()
    at.sidebar.radio[1].set_value("Most confident first").run()
    assert not at.exception


def test_app_without_runs(tmp_path, monkeypatch):
    monkeypatch.setenv("PATHOLAB_OUTPUTS", str(tmp_path / "nothing"))
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert "No results" in at.info[0].value
