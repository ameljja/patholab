# PathoLab

Educational digital-pathology project: from classifying small tissue patches
(**PatchCamelyon**) to analysing whole-slide images (**CAMELYON16**) with a heatmap
of the probability of breast-cancer metastasis in a sentinel lymph node.

> ⚠️ **Disclaimer.** This is a research and educational project. It is **not a
> medical device**, it has not been clinically validated, and it must not be
> used for diagnosis or any clinical decision-making.

## Status

Work proceeds in stages described in [PLAN.md](PLAN.md).

- [x] Stage 0 — project skeleton, PCam download script
- [x] Stage 1 — PCam exploration ([notebook](notebooks/01_pcam_eda.ipynb))
- [x] Stage 2 — CNN baseline (ResNet18, test AUC 0.949)
- [ ] Stage 3 — pathology foundation model + linear probe
- [ ] Stage 4 — first whole-slide image
- [ ] Stage 5 — tumour heatmap
- [ ] Stage 6 — Streamlit viewer
- [ ] Stage 7 (optional) — slide-level MIL

## Setup

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest
uv run ruff check . && uv run ruff format .
```

Training scripts run on CPU and automatically use CUDA or Apple MPS when available.

## Data

Only public, anonymised datasets are used. Raw data lives in `data/` and generated
artefacts in `outputs/`; both are git-ignored.

### PatchCamelyon (PCam)

327,680 RGB patches of 96×96 px extracted from CAMELYON16 lymph-node slides, with a
binary label: does the central 32×32 px region contain tumour tissue?

```bash
uv run python scripts/download_pcam.py                  # all splits (~8 GB compressed)
uv run python scripts/download_pcam.py --splits valid test   # smaller, ~1.6 GB
```

The script downloads from [Zenodo record 2546921](https://zenodo.org/records/2546921),
checks MD5 checksums and decompresses the HDF5 files into `data/pcam/`.

- Source: B. S. Veeling et al., *Rotation Equivariant CNNs for Digital Pathology*,
  MICCAI 2018 — <https://github.com/basveeling/pcam>
- License: CC0 per the authors' repository (the Zenodo record lists MIT).
- Derived from CAMELYON16: B. Ehteshami Bejnordi et al., JAMA 2017.

## Results

PCam test set (full, 32,768 patches). Threshold 0.5 for accuracy / F1 / sensitivity / specificity.

| Stage | Model | Training data | Test AUC | Accuracy | F1 | Sensitivity | Specificity |
|---|---|---|---|---|---|---|---|
| 2 | ResNet18, ImageNet weights, fine-tuned 5 epochs | 20k of 262k patches | 0.949 | 0.869 | 0.861 | 0.810 | 0.927 |

Reproduce: `uv run python -m patholab.train --config configs/resnet18_pcam.yaml`
(≈5 min on an Apple M1 with MPS; runs on CPU too, just slower).

<img src="docs/figures/stage2_resnet18_confusion.png" width="320" alt="Stage 2 confusion matrix">

## Viewer (early version)

A small Streamlit app to browse test-set predictions: metrics with an adjustable
decision threshold, confusion matrix, and a gallery of patches filtered by outcome
(missed tumours, false alarms, ...). It only reads precomputed files from `outputs/`.

```bash
uv run python -m patholab.evaluate --run outputs/resnet18_pcam --save   # once, if missing
uv run streamlit run app/streamlit_app.py                               # http://localhost:8501
```

## Project layout

```
data/            raw data (git-ignored)
outputs/         models, features, heatmaps (git-ignored)
src/patholab/    library code: datasets, models, wsi, train/evaluate/heatmap
app/             Streamlit viewer
notebooks/       exploration and visualisations
configs/         YAML experiment configs
scripts/         one-off utilities (data download)
docs/glossary.md histology / pathology glossary
tests/
```
