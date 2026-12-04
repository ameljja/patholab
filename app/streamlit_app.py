"""PathoLab viewer: PCam test predictions and whole-slide tumour heatmaps.

Two pages, each in its own file:
- slide_page.py: Stage 5 heatmaps (outputs/<run>/<slide>/, written by patholab.heatmap), with a
  zoomed-in view of any tile read from the slide file;
- pcam_page.py: PCam test predictions of a trained run, with a patch gallery.

The app only reads precomputed results; no model runs here. Run from the repository root:
    uv run streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import streamlit as st

st.set_page_config(page_title="PathoLab", page_icon="🔬", layout="wide")
st.caption(
    "PathoLab: research and educational project. **This is not a medical device** "
    "and must not be used for diagnosis."
)
st.navigation(
    [
        st.Page("slide_page.py", title="Whole slides", icon="🧫", default=True),
        st.Page("pcam_page.py", title="PCam patches", icon="🔬"),
    ]
).run()
