"""Whole-slide page of the PathoLab viewer: Stage 5 heatmaps and a zoom into any tile.

Results come from outputs/<run>/<slide>/ (patholab.heatmap); the slide file in data/wsi is
opened only to read the zoomed-in views of the selected tile.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st
import yaml
from PIL import Image
from streamlit_image_coordinates import streamlit_image_coordinates

from patholab.metrics import tile_agreement
from patholab.slide_view import (
    SlideResult,
    display_to_level0,
    list_result_slides,
    load_result,
    render_overlay,
    tile_at,
    tile_context,
    tile_full_resolution,
    tile_outcome,
    tile_outcomes,
    tissue_crop,
)
from patholab.wsi.annotations import Polygon, read_asap_xml
from patholab.wsi.slide import SlideLike, open_slide

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = Path(os.environ.get("PATHOLAB_OUTPUTS", REPO_ROOT / "outputs"))

CROP_MARGIN_TILES = 3  # tiles of empty glass kept around the tissue in the overview
CONTEXT_TILES = 7  # width of the neighbourhood view, in tiles (~0.65 mm)
ZOOM_PX = 384  # side of each zoomed-in view on screen
LIST_LENGTH = 25  # entries per "Go to" list
SELECTED_COLOR = "#00ff00"
CLICK_IMAGE_QUALITY = 85  # JPEG quality of the clickable overview sent to the browser

# What the "Go to" lists contain: (label, outcome filter, sort by descending probability?)
TILE_LISTS = {
    "False alarms (highest P first)": ("FP", True),
    "Missed tumour (lowest P first)": ("FN", False),
    "Detected tumour (highest P first)": ("TP", True),
    "Highest P on the slide": (None, True),
}


def list_heatmap_runs() -> list[str]:
    if not OUTPUTS_DIR.is_dir():
        return []
    return sorted(d.name for d in OUTPUTS_DIR.iterdir() if list_result_slides(d))


@st.cache_data
def run_config(run: str) -> dict[str, Any]:
    path = OUTPUTS_DIR / run / "config.yaml"
    return yaml.safe_load(path.read_text()) if path.exists() else {}


def slide_data_dir(cfg: dict[str, Any]) -> Path:
    """Where the slide files and annotations of a run live (from the run's wsi config)."""
    if "PATHOLAB_WSI_DATA" in os.environ:
        return Path(os.environ["PATHOLAB_WSI_DATA"])
    wsi_cfg_path = REPO_ROOT / cfg.get("wsi_config", "configs/wsi.yaml")
    if wsi_cfg_path.exists():
        return REPO_ROOT / yaml.safe_load(wsi_cfg_path.read_text())["data"]["dir"]
    return REPO_ROOT / "data" / "wsi"


@st.cache_data
def cached_result(run: str, slide: str) -> SlideResult:
    return load_result(OUTPUTS_DIR / run, slide)


@st.cache_data(hash_funcs={SlideResult: lambda r: r.name})
def cached_index_grid(_name: str, result: SlideResult) -> np.ndarray:
    return result.tile_index_grid()


@st.cache_data
def cached_polygons(xml_path: Path) -> list[Polygon]:
    return read_asap_xml(xml_path) if xml_path.exists() else []


@st.cache_resource
def cached_slide(path: Path) -> SlideLike | None:
    return open_slide(path) if path.exists() else None


def tiles_label(n: int) -> str:
    return f"{n:,} tile" if n == 1 else f"{n:,} tiles"


def tile_options(
    outcomes: np.ndarray, prob: np.ndarray, wanted: str | None, descending: bool
) -> list[int]:
    pool = np.flatnonzero(outcomes == wanted) if wanted else np.arange(len(prob))
    order = np.argsort(-prob[pool] if descending else prob[pool], kind="stable")
    return pool[order][:LIST_LENGTH].tolist()


def slides_page() -> None:
    st.title("Whole slides — tumour heatmaps")
    runs = list_heatmap_runs()
    if not runs:
        st.info(
            f"No heatmaps in `{OUTPUTS_DIR}`. Compute them first: "
            "`uv run python -m patholab.heatmap --config configs/heatmap_phikon.yaml`."
        )
        return

    with st.sidebar:
        st.header("Slide")
        run = st.selectbox("Heatmap run", runs)
        cfg = run_config(run)
        hcfg, ecfg = cfg.get("heatmap", {}), cfg.get("evaluation", {})
        slide_name = st.selectbox("Slide", list_result_slides(OUTPUTS_DIR / run))
        opacity = st.slider(
            "Heatmap opacity",
            0.0,
            1.0,
            float(hcfg.get("alpha", 0.8)),
            0.05,
            help="Opacity of a tile with P = 1; lower probabilities are proportionally fainter.",
        )
        threshold = st.slider(
            "Decision threshold",
            0.01,
            0.99,
            float(hcfg.get("threshold", 0.5)),
            0.01,
            help="A tile with tumour probability ≥ threshold counts as “tumour”.",
        )
        show_outline = st.checkbox("Pathologists' outline", value=True)

    result = cached_result(run, slide_name)
    data_dir = slide_data_dir(cfg)
    polygons = cached_polygons(data_dir / f"{slide_name}.xml")
    truth = result.tumour_fraction >= ecfg.get("min_tumour_fraction", 0.5)
    outcomes = tile_outcomes(result.prob, truth, threshold)
    agreement = tile_agreement(truth, result.prob, threshold)

    # --- slide metrics -------------------------------------------------------------------
    tile_mm2 = (result.extent * result.mpp0 / 1000) ** 2
    cols = st.columns(6)
    cols[0].metric("Tissue tiles", f"{len(result.prob):,}", help=f"{tile_mm2:.4f} mm² each")
    cols[1].metric(
        "Max P", f"{result.prob.max():.3f}", help="The single most suspicious tile on the slide."
    )
    cols[2].metric(
        "Tile AUC",
        "—" if "auc" not in agreement else f"{agreement['auc']:.3f}",
        help="How well P ranks tumour above normal tiles; independent of the threshold. "
        "Undefined on a slide without tumour.",
    )
    cols[3].metric(
        "Dice",
        "—" if agreement["dice"] is None else f"{agreement['dice']:.2f}",
        help="Overlap of predicted and annotated tumour tiles (1 = perfect).",
    )
    cols[4].metric("False alarms", tiles_label(agreement["false_positive_tiles"]))
    cols[5].metric("Missed tumour", tiles_label(agreement["false_negative_tiles"]))
    if not polygons:
        st.caption(
            "This slide has no annotated metastasis: "
            "every tile above the threshold is a false alarm."
        )

    # --- tile selection ------------------------------------------------------------------
    key = f"tile:{run}:{slide_name}"
    with st.sidebar:
        st.header("Go to a tile")
        # A new list selects its first tile; picking from a list or clicking on the heatmap
        # both write the selection to st.session_state[key], whichever happened last wins.
        list_name = st.radio(
            "List", list(TILE_LISTS), on_change=st.session_state.pop, args=(key, None)
        )
        wanted, descending = TILE_LISTS[list_name]
        options = tile_options(outcomes, result.prob, wanted, descending)
        if options:
            list_key = f"list:{key}:{list_name}"
            picked = st.selectbox(
                f"{len(options)} tiles",
                options,
                key=list_key,
                format_func=lambda i: (
                    f"P = {result.prob[i]:.3f} · ({result.coords[i][0]:,}, {result.coords[i][1]:,})"
                ),
                on_change=lambda: st.session_state.update({key: st.session_state[list_key]}),
            )
            if st.session_state.get(key) is None:
                st.session_state[key] = picked
        else:
            st.caption("No tiles in this list at this threshold.")
    selected = st.session_state.get(key)

    # --- overview + zoom -----------------------------------------------------------------
    left, right = st.columns([3, 2])
    with left:
        crop = tissue_crop(result, CROP_MARGIN_TILES)
        overview = render_overlay(
            result,
            opacity=opacity,
            colormap=hcfg.get("colormap", "inferno"),
            polygons=polygons if show_outline else [],
            outline_color=hcfg.get("outline_color", "#00e5ff"),
            selected=selected,
            selected_color=SELECTED_COLOR,
            crop=crop,
        )
        click = streamlit_image_coordinates(
            overview,
            width="stretch",
            key=f"click:{key}",
            image_format="JPEG",
            jpeg_quality=CLICK_IMAGE_QUALITY,
            cursor="crosshair",
        )
        handle_click(click, result, crop, key)
        st.caption(
            "Click a tile to zoom in. Brighter, more opaque tiles = higher tumour probability. "
            "Cyan line = pathologists' outline; green ring = selected tile."
        )
    with right:
        show_tile(result, selected, truth, threshold, cached_slide(data_dir / f"{slide_name}.tif"))


def handle_click(
    click: dict[str, Any] | None, result: SlideResult, crop: tuple[int, int, int, int], key: str
) -> None:
    """Select the tile under a new click on the overview, then redraw with it highlighted."""
    if not click or click.get("unix_time") == st.session_state.get(f"handled:{key}"):
        return  # no click yet, or this click was already handled in an earlier rerun
    st.session_state[f"handled:{key}"] = click.get("unix_time")
    x0, y0 = display_to_level0(
        (click["x"], click["y"]),
        (click["width"], click["height"]),
        crop,
        result.overview_downsample,
    )
    index = tile_at(result, cached_index_grid(result.name, result), x0, y0)
    if index is None:
        st.toast(
            "No tissue tile there: the model only looked at tiles at least half covered by tissue."
        )
        return
    st.session_state[key] = index
    st.rerun()


def show_tile(
    result: SlideResult,
    index: int | None,
    truth: np.ndarray,
    threshold: float,
    slide: SlideLike | None,
) -> None:
    if index is None:
        st.info("Click a tile on the heatmap, or choose one from a list in the sidebar.")
        return
    p, fraction = float(result.prob[index]), float(result.tumour_fraction[index])
    outcome = tile_outcome(p, bool(truth[index]), threshold)
    x, y = result.coords[index]
    labels = {
        "TP": "detected tumour",
        "FP": "false alarm",
        "FN": "missed tumour",
        "TN": "correctly normal",
    }
    st.subheader(f"P(tumour) = {p:.3f} · {labels[outcome]}")
    st.markdown(
        f"- inside the pathologists' outline: **{fraction:.0%}** of the tile\n"
        f"- position: ({x * result.mpp0 / 1000:.2f} mm, {y * result.mpp0 / 1000:.2f} mm) "
        f"from the top-left corner of the slide"
    )
    if slide is None:
        st.info(
            "Slide file not found in the data directory, so the zoomed-in views are unavailable."
        )
        return
    side_um = result.extent * result.mpp0
    st.image(
        tile_context(slide, result, index, CONTEXT_TILES, ZOOM_PX),
        caption=f"Neighbourhood, {CONTEXT_TILES * side_um / 1000:.2f} mm across (tile in green)",
        width=ZOOM_PX,
    )
    full = tile_full_resolution(slide, result, index, round(result.extent))
    st.image(
        Image.fromarray(full).resize((ZOOM_PX, ZOOM_PX), Image.Resampling.LANCZOS),
        caption=f"The tile at full scanner resolution ({result.mpp0:.2f} µm/px, “40x”), "
        f"{side_um:.0f} µm across. The model saw it at 96 px (~1 µm/px, “10x”).",
        width=ZOOM_PX,
    )


slides_page()
