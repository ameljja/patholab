# PathoLab — learning digital pathology and AI

## About the project
PathoLab is an educational and portfolio project: from classifying small tissue
patches (PatchCamelyon) to analysing whole-slide images (WSI) with a heatmap of the
probability of breast-cancer metastasis in a lymph node (CAMELYON16).

The author is an experienced software engineer who is **learning histology and
pathology**. Goal: a working project on GitHub + an understanding of what is going
on in the tissue.

## How to work with me
- Reply to me in Polish. Code, code comments and everything in the repository
  (README, glossary, notebooks, app UI) are in English.
- Teacher mode: for every new medical term (H&E, sentinel node, micrometastasis,
  magnification levels, staining) add a 2–3 sentence explanation and record it in
  `docs/glossary.md`.
- Don't write too much at once: one stage from `notes/PLAN.md` (kept locally, not
  in git) at a time, and at the end of each stage a short summary of what we did
  and what I learned.
- Before adding a dependency, say why. Prefer simple solutions.
- Don't assume a GPU. Every training script must run on CPU (slower) and
  automatically use CUDA/MPS when available.

## Stack
- Python 3.11+, environment management: `uv`
- PyTorch, torchvision, timm (models), scikit-learn (metrics)
- OpenSlide (`openslide-python` + `openslide-bin`) for reading WSIs
- h5py (PCam data and saved features), numpy, Pillow, opencv-python
- Streamlit (a simple results viewer)
- Tests: pytest; lint/format: ruff

## Structure
```
patholab/
  data/            # raw data — NEVER commit (in .gitignore)
  outputs/         # models, features, heatmaps — in .gitignore
  src/patholab/
    datasets/      # PCam, WSI tiles
    models/        # backbones, classification heads
    wsi/           # WSI loading, tissue mask, tiling, stain normalisation
    train.py
    evaluate.py
    heatmap.py
  app/streamlit_app.py
  notebooks/       # exploration, visualisations
  docs/glossary.md
  tests/
```

## Commands
- `uv sync` — install
- `uv run pytest` — tests
- `uv run ruff check . && uv run ruff format .`
- `uv run python -m patholab.train --config configs/<name>.yaml`
- `uv run streamlit run app/streamlit_app.py`

## Rules
- Experiment configuration in YAML in `configs/`, no magic numbers in code.
- Fixed seed, metrics (AUC, accuracy, F1) logged to `outputs/<run>/metrics.json`.
- WSI tiling must be lazy/streaming — a slide is >1 gigapixel, never load the whole
  thing into RAM.
- This is a research and educational project, not a medical device. Say so in the
  README.
- We only use public, anonymised datasets.
