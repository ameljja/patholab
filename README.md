# PathoLab

Educational digital-pathology project: from classifying small tissue patches
(**PatchCamelyon**) to analysing whole-slide images (**CAMELYON16**) with a heatmap
of the probability of breast-cancer metastasis in a sentinel lymph node.

**Project page:** <https://ameljja.github.io/patholab/>

**Why this project.** I'm a software engineer learning histology and pathology.
PathoLab is how I learn the domain hands-on: each stage pairs a modelling step with
the pathology behind it, and [docs/glossary.md](docs/glossary.md) collects what I've
learned along the way.

> ⚠️ **Disclaimer.** This is a research and educational project. It is **not a
> medical device**, it has not been clinically validated, and it must not be
> used for diagnosis or any clinical decision-making.

## Status

Work proceeds in stages:

- [x] Stage 0 — project skeleton, PCam download script
- [x] Stage 1 — PCam exploration ([notebook](notebooks/01_pcam_eda.ipynb))
- [x] Stage 2 — CNN baseline (ResNet18, test AUC 0.949)
- [x] Stage 3 — pathology foundation model + linear probe (Phikon, test AUC 0.981)
- [x] Stage 4 — first whole-slide image: tissue mask, tiling, stain normalisation ([notebook](notebooks/02_first_wsi.ipynb))
- [x] Stage 5 — tumour heatmap on whole slides (Dice 0.73–0.75 on two macrometastases)
- [x] Stage 6 — Streamlit viewer: whole-slide heatmaps with a zoom into any tile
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

### CAMELYON16 whole-slide images

400 H&E-stained sentinel lymph-node slides from two Dutch hospitals (Radboud UMC and UMC
Utrecht), with tumour outlines drawn by pathologists. The full set is ~700 GB; the project uses
four slides from the *test* set (the part PCam's test split was cut from, so none of them was
seen in training):

```bash
uv run python scripts/download_camelyon16.py           # 4 slides + annotations, ~3.4 GB
uv run python scripts/download_camelyon16.py --list    # what would be downloaded
```

Files come from the [CAMELYON16 bucket on AWS Open Data](https://registry.opendata.aws/camelyon/)
and are checked against the MD5 checksums published there. Slides are read with
[OpenSlide](https://openslide.org/) (installed as a Python wheel, no system package needed).

- Source: B. Ehteshami Bejnordi et al., *Diagnostic Assessment of Deep Learning Algorithms for
  Detection of Lymph Node Metastases in Women With Breast Cancer*, JAMA 2017 —
  <https://camelyon16.grand-challenge.org/>
- License: CC0.

## Results

PCam test set (full, 32,768 patches). Threshold 0.5 for accuracy / F1 / sensitivity / specificity.

| Stage | Model | Training data | Test AUC | Accuracy | F1 | Sensitivity | Specificity |
|---|---|---|---|---|---|---|---|
| 2 | ResNet18, ImageNet weights, fine-tuned 5 epochs | 20k of 262k patches | 0.949 | 0.869 | 0.861 | 0.810 | 0.927 |
| 3 | ResNet50, ImageNet weights, **frozen** + logistic regression | same 20k | 0.908 | 0.814 | 0.796 | 0.726 | 0.901 |
| 3 | **Phikon** (ViT-B, self-supervised on TCGA histology), **frozen** + logistic regression | same 20k | **0.981** | **0.925** | **0.921** | **0.873** | **0.976** |

All three use the same class-balanced 20k training patches (same seed) and the full test set.

**Takeaway.** A frozen backbone pretrained on *histology* with a plain logistic regression on
top beats a CNN fine-tuned end-to-end (AUC 0.98 vs 0.95), while a frozen backbone pretrained on
*natural photos* (ImageNet) does clearly worse (0.91). What the backbone was pretrained on
matters more than training the whole network on our small labelled set.

Reproduce:

```bash
# Stage 2 (≈5 min on an Apple M1 with MPS; runs on CPU too, just slower)
uv run python -m patholab.train --config configs/resnet18_pcam.yaml
# Stage 3: extract frozen features once (Phikon ≈35 min on M1), then fit the probe (seconds)
uv run python -m patholab.features --config configs/probe_phikon.yaml
uv run python -m patholab.linear_probe --config configs/probe_phikon.yaml
```

Phikon: [owkin/phikon](https://huggingface.co/owkin/phikon) (revision pinned in the config),
Owkin non-commercial license — used here for research and education only.

<img src="docs/figures/stage2_resnet18_confusion.png" width="320" alt="Stage 2 ResNet18 confusion matrix">
<img src="docs/figures/stage3_phikon_confusion.png" width="320" alt="Stage 3 Phikon probe confusion matrix">

## Whole-slide images

`patholab.wsi` turns a multi-gigabyte slide into tiles a model can read, without ever loading
the slide into memory ([notebook](notebooks/02_first_wsi.ipynb), parameters in
[`configs/wsi.yaml`](configs/wsi.yaml)):

- **resolution pyramid** — every level is described in µm/px, so code asks for a physical
  resolution rather than a level number and works across scanners;
- **tissue mask** — threshold on HSV saturation of a 16 µm/px overview, computed in under a
  second; the triangle method keeps pale tissue (fat, stroma) that Otsu's method discards;
- **lazy tiling** — tile coordinates come from the mask, pixels are read one tile at a time at
  the same physical scale as PCam (96 px at ~0.97 µm/px);
- **Macenko stain normalisation** — maps each hospital's H&E colours onto one reference,
  estimated once per slide.

<img src="docs/figures/stage4_tissue_threshold.jpg" alt="Saturation histogram of a CAMELYON16 slide with the Otsu and triangle thresholds, and the tissue each one keeps">

<img src="docs/figures/stage4_magnification.jpg" alt="The same metastasis at 0.6x, 2.5x, 10x and 40x, read from one slide file">

<img src="docs/figures/stage4_stain_normalisation.jpg" alt="Tiles from two hospitals before and after Macenko stain normalisation">

## Tumour heatmaps

`patholab.heatmap` runs the Stage 3 model (frozen Phikon + logistic regression, trained only
on PCam patches) over every tissue tile of a slide and draws the tumour probability over the
thumbnail. Where CAMELYON16 provides the pathologists' outline, every tile also gets a true
label (≥ 50% of the tile inside the outline) and the heatmap is scored against it, counted in
tiles of ~93 µm. All four slides come from the CAMELYON16 test set, unseen in training.

| Slide | Ground truth | Tissue tiles | Tumour, annotated | Tumour, predicted (P ≥ 0.5) | Tile AUC | Dice @ 0.5 | Dice @ 0.9 | False-alarm tiles @ 0.5 |
|---|---|---|---|---|---|---|---|---|
| test_001 | macrometastasis, Utrecht | 26,429 | 5.3 mm² | 8.8 mm² | 0.9995 | 0.75 | 0.94 | 401 (1.5%) |
| test_051 | macrometastasis, Radboud | 12,416 | 3.9 mm² | 6.3 mm² | 0.994 | 0.73 | 0.67 | 294 (2.5%) |
| test_065 | micrometastasis, Utrecht | 9,101 | 0.08 mm² | 1.1 mm² | 1.000 | 0.13 | 0.75 | 123 (1.4%) |
| test_062 | no metastasis, Utrecht | 10,021 | — | 1.3 mm² | — | — | — | 146 (1.5%) |

**Reading the table.** The model *ranks* tiles almost perfectly (tile AUC ≥ 0.99: tumour tiles
nearly always score higher than normal ones), and it finds every annotated tumour, including
the 9-tile micrometastasis. What hurts is the threshold. The probe was trained on PCam, where
half of the patches are tumour; on these slides tumour is 0.1–4% of the tissue tiles, so even a
1.5% false-alarm rate produces more false tiles than a micrometastasis has true ones (Dice
0.13). A stricter threshold helps on some slides and hurts on others (test_051, from the other
hospital, has lower-scoring tumour), so it is reported for several thresholds in
`metrics.json` rather than tuned on these test slides. Turning a heatmap into one
"metastasis yes / no" answer per slide is the subject of Stage 7.

<img src="docs/figures/stage5_heatmap_test_001.jpg" alt="test_001: the pathologists' outline of two metastases, and the model's heatmap lighting up exactly inside them">

<img src="docs/figures/stage5_heatmap_test_065.jpg" alt="test_065: a micrometastasis at the edge of a lymph node, found by the model together with scattered false alarms">

```bash
# needs the slides (scripts/download_camelyon16.py) and the fitted Stage 3 probe
uv run python -m patholab.linear_probe --config configs/probe_phikon.yaml   # writes probe.joblib
uv run python -m patholab.heatmap --config configs/heatmap_phikon.yaml      # ≈30 min on M1
```

Tile features are cached in `outputs/features/wsi/`, so re-running with another threshold or
probe takes seconds. Per-slide results (`tiles.npz`, `overlay.png`) and `metrics.json` go to
`outputs/heatmap_phikon/`.

## Viewer

A Streamlit app that only reads precomputed results from `outputs/` (no model runs in it):

- **Whole slides** — pick a slide, adjust the heatmap opacity and the decision threshold (the
  slide's Dice, false alarms and missed tumour tiles update with it), toggle the pathologists'
  outline, then click any tile on the heatmap, or jump to one from a list (false alarms by
  probability, missed tumour, detected tumour). The selected tile is read from the slide file twice: with its ~0.65 mm
  neighbourhood, and at the scanner's full resolution (~0.23 µm/px, "40x").
- **PCam patches** — test-set metrics with an adjustable threshold, confusion matrix, and a
  gallery of patches filtered by outcome (missed tumours, false alarms, ...).

![Whole-slide page: clicking a tile inside a metastasis and then a false alarm in fat tissue, each shown with its neighbourhood and at 40x](docs/figures/stage6_viewer.gif)

![PCam page: metrics, confusion matrix and a gallery of test patches for the Phikon linear probe](docs/figures/viewer.jpg)

```bash
uv run streamlit run app/streamlit_app.py      # http://localhost:8501
# PCam page needs saved predictions (written by train / linear_probe, or):
uv run python -m patholab.evaluate --run outputs/resnet18_pcam --save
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

## License

The code is released under the [MIT License](LICENSE). It does not cover the data or
model weights used by the project, which keep their own terms: PCam and CAMELYON16 are
CC0, and Phikon weights are under Owkin's non-commercial license.
