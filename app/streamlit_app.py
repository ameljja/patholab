"""PathoLab viewer — early version: browse PCam test predictions of a trained run.

The app only reads precomputed results from outputs/<run>/predictions_test.npz
(written by patholab.train or `patholab.evaluate --save`); no model runs here.
Stage 6 will extend it with whole-slide images and heatmaps.

Run from the repository root:
    uv run streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import streamlit as st
import yaml
from PIL import Image, ImageDraw

from patholab.datasets.pcam import pcam_file
from patholab.metrics import compute_metrics, load_predictions, predictions_path

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = Path(os.environ.get("PATHOLAB_OUTPUTS", REPO_ROOT / "outputs"))
DATA_DIR = Path(os.environ.get("PATHOLAB_DATA", REPO_ROOT / "data" / "pcam"))
SPLIT = "test"

GRID_COLS = 8
ZOOM = 2  # 96 px patches are tiny on screen; nearest-neighbour upscaling keeps pixels honest
LABEL_BOX = (32, 32, 63, 63)  # central 32x32 region the PCam label refers to
BOX_COLOR = (0, 230, 0)
OUTCOME_COLORS = {"FN": (220, 30, 30), "FP": (255, 150, 0)}  # frame colour for errors

OUTCOMES = {
    "All": None,
    "Missed tumours (FN)": "FN",
    "False alarms (FP)": "FP",
    "Detected tumours (TP)": "TP",
    "Correctly normal (TN)": "TN",
}


def list_runs() -> list[str]:
    if not OUTPUTS_DIR.is_dir():
        return []
    return sorted(d.name for d in OUTPUTS_DIR.iterdir() if predictions_path(d, SPLIT).exists())


@st.cache_data
def cached_predictions(run: str) -> dict[str, np.ndarray]:
    return load_predictions(OUTPUTS_DIR / run, SPLIT)


@st.cache_data
def default_threshold(run: str) -> float:
    cfg_path = OUTPUTS_DIR / run / "config.yaml"
    if cfg_path.exists():
        return float(yaml.safe_load(cfg_path.read_text())["eval"]["threshold"])
    return 0.5


@st.cache_resource
def images_dataset() -> h5py.Dataset:
    return h5py.File(pcam_file(DATA_DIR, SPLIT, "x"), "r")["x"]


def read_patches(indices: np.ndarray) -> np.ndarray:
    """Read patches lazily; h5py needs sorted indices, so sort and restore the order."""
    order = np.argsort(indices)
    patches = images_dataset()[indices[order]]
    out = np.empty_like(patches)
    out[order] = patches
    return out


def outcome_labels(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    return np.select(
        [(y_true == 1) & (y_pred == 1), (y_true == 0) & (y_pred == 0), y_true == 1],
        ["TP", "TN", "FN"],
        default="FP",
    )


def render_patch(patch: np.ndarray, outcome: str) -> Image.Image:
    img = Image.fromarray(patch)
    draw = ImageDraw.Draw(img)
    draw.rectangle(LABEL_BOX, outline=BOX_COLOR)
    if outcome in OUTCOME_COLORS:
        draw.rectangle((0, 0, 95, 95), outline=OUTCOME_COLORS[outcome], width=3)
    return img.resize((96 * ZOOM, 96 * ZOOM), Image.NEAREST)


def main() -> None:
    st.set_page_config(page_title="PathoLab", page_icon="🔬", layout="wide")
    st.title("PathoLab — results viewer")
    st.caption(
        "Research and educational project. **This is not a medical device** "
        "and must not be used for diagnosis."
    )

    runs = list_runs()
    if not runs:
        st.info(
            f"No results in `{OUTPUTS_DIR}`. Train a model "
            "(`uv run python -m patholab.train --config configs/resnet18_pcam.yaml`) "
            "or save predictions "
            "(`uv run python -m patholab.evaluate --run outputs/<run> --save`)."
        )
        return

    with st.sidebar:
        st.header("Settings")
        run = st.selectbox("Model (run)", runs)
        threshold = st.slider(
            "Decision threshold",
            min_value=0.01,
            max_value=0.99,
            value=default_threshold(run),
            step=0.01,
            help="A patch with tumour probability ≥ threshold is classified as “tumour”.",
        )
        choice = st.radio("Show", list(OUTCOMES))
        order = st.radio("Order", ["Random", "Most confident first"])
        n_show = st.select_slider("Number of patches", options=[16, 32, 64], value=32)
        if st.button("🎲 Draw new"):
            st.session_state["draw"] = st.session_state.get("draw", 0) + 1

    pred = cached_predictions(run)
    y_true, y_prob, indices = pred["y_true"], pred["y_prob"], pred["indices"]
    y_pred = (y_prob >= threshold).astype(int)
    outcomes = outcome_labels(y_true, y_pred)
    m = compute_metrics(y_true, y_prob, threshold)

    # --- metrics -------------------------------------------------------------
    cols = st.columns(5)
    cols[0].metric("AUC", f"{m['auc']:.3f}", help="Does not depend on the threshold.")
    cols[1].metric("Accuracy", f"{m['accuracy']:.3f}")
    cols[2].metric("Sensitivity", f"{m['sensitivity']:.3f}", help="Share of tumours detected.")
    cols[3].metric(
        "Specificity",
        f"{m['specificity']:.3f}",
        help="Share of normal patches classified as normal.",
    )
    cols[4].metric("F1", f"{m['f1']:.3f}")

    left, right = st.columns([1, 2])
    with left:
        (tn, fp), (fn, tp) = m["confusion_matrix"]
        st.subheader("Confusion matrix")
        st.dataframe(
            pd.DataFrame(
                [[tn, fp], [fn, tp]],
                index=["true: no tumour", "true: tumour"],
                columns=["model: no tumour", "model: tumour"],
            )
        )
    with right:
        st.subheader("How to read this")
        st.markdown(
            f"""
- **{SPLIT}** set: {m["n"]:,} patches, model `{run}`, threshold **{threshold:.2f}**.
- **Missed tumours (FN): {fn:,}**. The most dangerous error: a metastasis the model did not notice.
- **False alarms (FP): {fp:,}**. A pathologist would check them anyway.
- Lower the threshold and sensitivity rises at the cost of specificity (fewer FN, more FP).
"""
        )

    # --- gallery -------------------------------------------------------------
    st.subheader(f"Patches: {choice[0].lower()}{choice[1:]}")
    st.caption(
        "The green box is the central 32×32 px region the label refers to. "
        "A red border marks a missed tumour (FN), an orange one a false alarm (FP). "
        "`y` = true label, `p` = tumour probability according to the model."
    )
    wanted = OUTCOMES[choice]
    pool = np.flatnonzero(outcomes == wanted) if wanted else np.arange(len(y_true))
    if len(pool) == 0:
        st.info("No patches in this category at this threshold.")
        return

    if order == "Random":
        rng = np.random.default_rng(st.session_state.get("draw", 0))
        pick = rng.choice(pool, size=min(n_show, len(pool)), replace=False)
    else:
        # confidence = distance from 0.5 in the direction the model predicted
        confidence = np.abs(y_prob[pool] - 0.5)
        pick = pool[np.argsort(-confidence)[:n_show]]

    patches = read_patches(indices[pick])
    grid = st.columns(GRID_COLS)
    for k, (j, patch) in enumerate(zip(pick, patches, strict=True)):
        grid[k % GRID_COLS].image(
            render_patch(patch, str(outcomes[j])),
            caption=f"#{indices[j]} · y={y_true[j]} · p={y_prob[j]:.2f}",
            width="stretch",
        )


main()
