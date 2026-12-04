"""Smoke tests for the Streamlit viewer using synthetic data and predictions."""

from pathlib import Path

import h5py
import numpy as np
import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

from patholab.datasets.pcam import pcam_file
from patholab.metrics import save_predictions

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


def open_pcam_page() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=30).run()
    return at.switch_page("pcam_page.py").run()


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
    at = open_pcam_page()
    assert not at.exception
    assert [m.label for m in at.metric][:2] == ["AUC", "Accuracy"]


@pytest.mark.parametrize("choice", ["Missed tumours (FN)", "False alarms (FP)"])
def test_app_error_filters(fake_env, choice):
    at = open_pcam_page()
    at.sidebar.radio[0].set_value(choice).run()
    at.sidebar.radio[1].set_value("Most confident first").run()
    assert not at.exception


def test_app_without_runs(tmp_path, monkeypatch):
    monkeypatch.setenv("PATHOLAB_OUTPUTS", str(tmp_path / "nothing"))
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert "No heatmaps" in at.info[0].value  # the whole-slide page is the default
    at.switch_page("pcam_page.py").run()
    assert not at.exception
    assert "No results" in at.info[0].value


# --- whole-slide page ----------------------------------------------------------------------


@pytest.fixture
def fake_heatmap(tmp_path, monkeypatch):
    """A Stage 5 result for a 4 x 6 tile slide: tumour (P high) in the right-hand columns."""
    outputs, slide_dir = tmp_path / "outputs", tmp_path / "outputs" / "heatmap_fake" / "s1"
    slide_dir.mkdir(parents=True)
    rows, cols, extent = 4, 6, 64
    coords = np.array([(c * extent, r * extent) for r in range(rows) for c in range(cols)])
    prob = np.where(coords[:, 0] >= 4 * extent, 0.95, 0.1).astype(np.float32)
    prob[0] = 0.7  # one false alarm
    tumour = (coords[:, 0] >= 4 * extent).astype(np.float32)
    tumour[cols - 1] = 1.0
    prob[cols - 1] = 0.2  # one missed tumour tile
    np.savez_compressed(
        slide_dir / "tiles.npz",
        coords=coords,
        tissue=np.ones(len(coords), np.float32),
        prob=prob,
        tumour_fraction=tumour,
        heatmap=prob.reshape(rows, cols),
        tile_extent=float(extent),
        tile_stride=float(extent),
        overview_downsample=8.0,
        mpp0=0.25,
    )
    Image.new("RGB", (cols * 8, rows * 8), (230, 180, 210)).save(slide_dir / "thumbnail.jpg")
    monkeypatch.setenv("PATHOLAB_OUTPUTS", str(outputs))
    monkeypatch.setenv("PATHOLAB_WSI_DATA", str(tmp_path / "no_slides"))
    return outputs


def test_slide_page_shows_metrics_and_tile_lists(fake_heatmap):
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Tissue tiles"] == "24"
    assert metrics["False alarms"] == "1 tile" and metrics["Missed tumour"] == "1 tile"
    # The first list holds the false alarm; selecting it shows its details.
    assert "false alarm" in at.subheader[0].value
    # Without the slide file the zoom is unavailable, but the page still works.
    assert any("Slide file not found" in i.value for i in at.info)


@pytest.mark.parametrize("list_name", ["Missed tumour (lowest P first)", "Highest P on the slide"])
def test_slide_page_lists_and_threshold(fake_heatmap, list_name):
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.sidebar.radio[0].set_value(list_name).run()
    at.sidebar.slider[1].set_value(0.99).run()  # nothing is "tumour" any more
    assert not at.exception
